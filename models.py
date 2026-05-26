"""
models.py  —  StandardGIN vs MultiGIN (Egressy et al. AAAI 2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)


def _agg_messages(x, edge_index, edge_attr, edge_enc, n_nodes):
    """Manual sum-aggregation over a given edge set."""
    if edge_index.shape[1] == 0:
        return torch.zeros(n_nodes, x.shape[1], device=x.device)
    src, dst = edge_index
    msgs = x[src]                                    # [E, H]
    if edge_attr is not None and edge_attr.shape[0] > 0:
        msgs = msgs + edge_enc(edge_attr)             # [E, H]
    agg = torch.zeros(n_nodes, x.shape[1], device=x.device)
    agg.scatter_add_(0, dst.unsqueeze(1).expand_as(msgs), msgs)
    return agg


class StandardGINLayer(nn.Module):
    """GIN — aggregates only forward (incoming) edges."""
    def __init__(self, hidden_dim, edge_dim):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * 2, hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        n = x.shape[0]
        # Forward edges only (direction flag == 1)
        if edge_attr is not None and edge_attr.shape[0] > 0:
            mask = edge_attr[:, -1] == 1.0
            ei_fwd = edge_index[:, mask]
            ea_fwd = edge_attr[mask]
        else:
            ei_fwd, ea_fwd = edge_index, edge_attr

        agg = _agg_messages(x, ei_fwd, ea_fwd, self.edge_enc, n)
        h = (1 + self.eps) * x + agg
        return self.mlp(h)


class MultiGINLayer(nn.Module):
    """Multi-GIN — reverse MP + port numbers + ego IDs (in node features)."""
    def __init__(self, hidden_dim, edge_dim):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_enc_in  = nn.Linear(edge_dim, hidden_dim)
        self.edge_enc_out = nn.Linear(edge_dim, hidden_dim)
        self.mlp = MLP(hidden_dim * 3, hidden_dim * 2, hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        n = x.shape[0]
        if edge_attr is not None and edge_attr.shape[0] > 0:
            flag = edge_attr[:, -1]
            fwd_m = (flag == 1.0)
            rev_m = (flag == 0.0)
            ei_fwd, ea_fwd = edge_index[:, fwd_m], edge_attr[fwd_m]
            ei_rev, ea_rev = edge_index[:, rev_m], edge_attr[rev_m]
        else:
            ei_fwd = ei_rev = edge_index
            ea_fwd = ea_rev = edge_attr

        agg_in  = _agg_messages(x, ei_fwd, ea_fwd, self.edge_enc_in,  n)
        agg_out = _agg_messages(x, ei_rev, ea_rev, self.edge_enc_out, n)
        h = torch.cat([(1 + self.eps) * x, agg_in, agg_out], dim=-1)
        return self.mlp(h)


class StandardGIN(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=64, out_dim=2,
                 num_layers=3, edge_dim=3, dropout=0.1):
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([
            StandardGINLayer(hidden_dim, edge_dim) for _ in range(num_layers)
        ])
        self.dropout = dropout
        self.clf = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim // 2, out_dim)
        )

    def forward(self, data):
        x = self.enc(data.x)
        for conv in self.convs:
            x = conv(x, data.edge_index, data.edge_attr)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.clf(x)


class MultiGIN(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=64, out_dim=2,
                 num_layers=3, edge_dim=3, dropout=0.1):
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([
            MultiGINLayer(hidden_dim, edge_dim) for _ in range(num_layers)
        ])
        self.dropout = dropout
        self.clf = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim // 2, out_dim)
        )

    def forward(self, data):
        x = self.enc(data.x)
        for conv in self.convs:
            x = conv(x, data.edge_index, data.edge_attr)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.clf(x)
