"""
train.py
========
Training loop, evaluation, and F1 comparison for
StandardGIN vs MultiGIN on all AML subgraph patterns.

Run:
    python train.py
"""

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGLoader

from graph_generator import (
    generate_circulant_graph,
    label_all_patterns,
    multigraph_to_pyg,
)
from models import StandardGIN, MultiGIN

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CFG = dict(
    n_nodes        = 300,     # nodes per graph (keep small for DFS cycle detection)
    avg_degree     = 6.0,
    radius         = 11.1,
    n_train        = 6,       # number of independent training graphs
    n_val          = 2,
    n_test         = 2,
    hidden_dim     = 64,
    num_layers     = 3,
    lr             = 1e-3,
    weight_decay   = 1e-4,
    epochs         = 80,
    dropout        = 0.1,
    degree_thresh  = 3,
    batch_size     = 1,       # 1 graph = 1 batch (graphs are small)
)

PATTERNS = ["degree_in", "degree_out", "fan_in", "fan_out", "scatter_gather",
            "cycle_3", "cycle_4"]


# ─────────────────────────────────────────────
# Dataset creation
# ─────────────────────────────────────────────

def build_dataset(n_graphs: int, start_seed: int = 0) -> list:
    """Generate n_graphs random circulant graphs with all pattern labels."""
    dataset = []
    for i in range(n_graphs):
        seed = start_seed + i * 7
        G = generate_circulant_graph(
            n=CFG['n_nodes'],
            avg_degree=CFG['avg_degree'],
            radius=CFG['radius'],
            seed=seed
        )
        pattern_labels = label_all_patterns(G, CFG['degree_thresh'])
        for pattern, labels in pattern_labels.items():
            data = multigraph_to_pyg(G, labels, use_ports=True)
            data.pattern = pattern
            data.graph_id = i
            dataset.append(data)
    return dataset


# ─────────────────────────────────────────────
# Training / Eval helpers
# ─────────────────────────────────────────────

def compute_class_weights(labels: torch.Tensor) -> torch.Tensor:
    """Inverse frequency weighting for imbalanced classes."""
    n_pos = labels.sum().item()
    n_neg = len(labels) - n_pos
    if n_pos == 0:
        return torch.tensor([1.0, 1.0])
    w_pos = (n_pos + n_neg) / (2.0 * n_pos)
    w_neg = (n_pos + n_neg) / (2.0 * n_neg)
    return torch.tensor([w_neg, w_pos])


def train_epoch(model, data_list, optimizer):
    model.train()
    total_loss = 0.0
    for data in data_list:
        data = data.to(DEVICE)
        optimizer.zero_grad()
        logits = model(data)                      # [N, 2]
        weights = compute_class_weights(data.y).to(DEVICE)
        loss = F.cross_entropy(logits, data.y, weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(data_list), 1)


@torch.no_grad()
def evaluate(model, data_list):
    model.eval()
    all_preds, all_labels = [], []
    per_pattern = {}

    for data in data_list:
        data = data.to(DEVICE)
        logits = model(data)
        preds = logits.argmax(dim=-1).cpu()
        labels = data.y.cpu()
        all_preds.append(preds)
        all_labels.append(labels)

        pattern = getattr(data, 'pattern', 'unknown')
        if pattern not in per_pattern:
            per_pattern[pattern] = {'preds': [], 'labels': []}
        per_pattern[pattern]['preds'].append(preds)
        per_pattern[pattern]['labels'].append(labels)

    # Per-pattern minority-class F1
    results = {}
    for pattern, d in per_pattern.items():
        preds_cat  = torch.cat(d['preds']).numpy()
        labels_cat = torch.cat(d['labels']).numpy()
        if labels_cat.sum() == 0:
            results[pattern] = 0.0
        else:
            results[pattern] = f1_score(labels_cat, preds_cat, pos_label=1,
                                        zero_division=0)
    return results


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────

def run_experiment(use_multi_gin: bool = False, verbose: bool = True):
    """Train one model variant and return per-pattern F1 on test set."""
    label = "MultiGIN" if use_multi_gin else "StandardGIN"
    if verbose:
        print(f"\n{'='*50}")
        print(f"  Training {label}")
        print(f"{'='*50}")

    # Build datasets
    train_data = build_dataset(CFG['n_train'], start_seed=0)
    val_data   = build_dataset(CFG['n_val'],   start_seed=1000)
    test_data  = build_dataset(CFG['n_test'],  start_seed=2000)

    ModelClass = MultiGIN if use_multi_gin else StandardGIN
    model = ModelClass(
        in_dim=2,
        hidden_dim=CFG['hidden_dim'],
        num_layers=CFG['num_layers'],
        edge_dim=3,
        dropout=CFG['dropout']
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CFG['lr'],
        weight_decay=CFG['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CFG['epochs']
    )

    best_val_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(1, CFG['epochs'] + 1):
        loss = train_epoch(model, train_data, optimizer)
        scheduler.step()

        if epoch % 10 == 0 or epoch == CFG['epochs']:
            val_f1 = evaluate(model, val_data)
            avg_val_f1 = np.mean(list(val_f1.values()))
            history.append({'epoch': epoch, 'loss': loss, 'val_f1': avg_val_f1})

            if avg_val_f1 > best_val_f1:
                best_val_f1 = avg_val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            if verbose:
                print(f"  Epoch {epoch:3d} | loss={loss:.4f} | val_f1={avg_val_f1:.3f}")

    # Reload best model
    if best_state:
        model.load_state_dict(best_state)

    test_f1 = evaluate(model, test_data)

    if verbose:
        print(f"\n  Test F1 per pattern ({label}):")
        for p, f1 in sorted(test_f1.items()):
            print(f"    {p:20s}: {f1:.3f}")

    return test_f1, history, model


def main():
    print(f"Device: {DEVICE}")
    print(f"Config: n={CFG['n_nodes']}, epochs={CFG['epochs']}")

    std_f1,   std_history,   _ = run_experiment(use_multi_gin=False)
    multi_f1, multi_history, _ = run_experiment(use_multi_gin=True)

    # Save results for the visualizer
    results = {
        "StandardGIN": {k: round(v, 4) for k, v in std_f1.items()},
        "MultiGIN":    {k: round(v, 4) for k, v in multi_f1.items()},
        "config":      CFG,
        "std_history":   std_history,
        "multi_history": multi_history,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*50)
    print("  FINAL COMPARISON")
    print("="*50)
    patterns = sorted(set(list(std_f1.keys()) + list(multi_f1.keys())))
    print(f"  {'Pattern':<22} {'StandardGIN':>12} {'MultiGIN':>10} {'Δ':>8}")
    print("  " + "-"*54)
    for p in patterns:
        s = std_f1.get(p, 0.0)
        m = multi_f1.get(p, 0.0)
        delta = m - s
        marker = " ✓" if delta > 0.05 else ""
        print(f"  {p:<22} {s:>12.3f} {m:>10.3f} {delta:>+8.3f}{marker}")

    print("\n  Results saved to results/experiment_results.json")
    return results


if __name__ == "__main__":
    main()
