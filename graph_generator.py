"""
graph_generator.py
==================
Random Circulant Graph Generator + Pattern Detection Algorithms
Reproduces Algorithm 2 and Appendix D from:
  "Provably Powerful Graph Neural Networks for Directed Multigraphs"
  Egressy et al., AAAI 2024  (arXiv:2306.11586v3)

Usage:
    from graph_generator import generate_circulant_graph, label_all_patterns
"""

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx
import networkx as nx
from collections import defaultdict


# ─────────────────────────────────────────────
# 1.  Random Circulant Graph Generator
# ─────────────────────────────────────────────

def generate_circulant_graph(
    n: int = 512,
    avg_degree: float = 6.0,
    radius: float = 11.1,
    seed: int = 42
) -> nx.MultiDiGraph:
    """
    Algorithm 2 from Egressy et al.
    
    Generates a directed multigraph where nodes sit on a ring and
    edges are formed by sampling a head node from a Gaussian centred
    at the tail node.

    Parameters
    ----------
    n          : number of nodes
    avg_degree : target average degree
    radius     : standard deviation of the Gaussian (locality parameter)
    seed       : RNG seed

    Returns
    -------
    G : nx.MultiDiGraph  — nodes are integers 0..n-1,
        each edge carries attribute 'timestamp' (int) and 'amount' (float)
    """
    rng = np.random.default_rng(seed)
    n_edges = int(n * avg_degree / 2)

    G = nx.MultiDiGraph()
    G.add_nodes_from(range(n))

    # Sample tail nodes uniformly
    tails = rng.integers(0, n, size=n_edges)

    # Sample head nodes from Gaussian centred at tail, rounded & wrapped
    offsets = rng.normal(0, radius, size=n_edges)
    heads = ((tails + np.round(offsets).astype(int)) % n).astype(int)

    # Assign timestamps (just a sequential integer per edge for ordering)
    for i, (u, v) in enumerate(zip(tails.tolist(), heads.tolist())):
        if u != v:  # skip self-loops to keep patterns meaningful
            amount = float(rng.exponential(1.0))
            G.add_edge(u, v, timestamp=i, amount=amount)

    return G


# ─────────────────────────────────────────────
# 2.  Pattern Detection Algorithms
# ─────────────────────────────────────────────

def _fan_in(G: nx.MultiDiGraph, node: int) -> int:
    """Number of unique in-neighbours."""
    return len(set(u for u, _ in G.in_edges(node)))


def _fan_out(G: nx.MultiDiGraph, node: int) -> int:
    """Number of unique out-neighbours."""
    return len(set(v for _, v in G.out_edges(node)))


def label_degree_in(G: nx.MultiDiGraph, threshold: int = 3) -> torch.Tensor:
    """Label nodes with in-degree > threshold as positive."""
    labels = torch.zeros(G.number_of_nodes(), dtype=torch.long)
    for v in G.nodes():
        if G.in_degree(v) > threshold:
            labels[v] = 1
    return labels


def label_degree_out(G: nx.MultiDiGraph, threshold: int = 3) -> torch.Tensor:
    """Label nodes with out-degree > threshold as positive."""
    labels = torch.zeros(G.number_of_nodes(), dtype=torch.long)
    for v in G.nodes():
        if G.out_degree(v) > threshold:
            labels[v] = 1
    return labels


def label_fan_in(G: nx.MultiDiGraph, threshold: int = 3) -> torch.Tensor:
    """Label nodes with fan-in > threshold as positive."""
    labels = torch.zeros(G.number_of_nodes(), dtype=torch.long)
    for v in G.nodes():
        if _fan_in(G, v) > threshold:
            labels[v] = 1
    return labels


def label_fan_out(G: nx.MultiDiGraph, threshold: int = 3) -> torch.Tensor:
    """Label nodes with fan-out > threshold as positive."""
    labels = torch.zeros(G.number_of_nodes(), dtype=torch.long)
    for v in G.nodes():
        if _fan_out(G, v) > threshold:
            labels[v] = 1
    return labels


def label_directed_cycle(G: nx.MultiDiGraph, k: int = 3) -> torch.Tensor:
    """
    Label nodes that participate in at least one directed cycle of length k.
    Uses simple DFS-based path search — feasible for small graphs.
    """
    labels = torch.zeros(G.number_of_nodes(), dtype=torch.long)
    # Convert to simple DiGraph for cycle search (ignore parallel edges for pattern check)
    simple = nx.DiGraph(G)
    nodes = list(simple.nodes())

    for start in nodes:
        # DFS up to depth k from start; check if we can return to start in exactly k steps
        def dfs(path):
            if len(path) == k:
                if simple.has_edge(path[-1], start):
                    # Found a directed k-cycle; mark all nodes in it
                    for nd in path:
                        labels[nd] = 1
                return
            for nbr in simple.successors(path[-1]):
                if nbr != start and nbr not in path:
                    dfs(path + [nbr])

        if len(nodes) < 300:  # only feasible for small graphs
            dfs([start])

    return labels


def label_scatter_gather(G: nx.MultiDiGraph, min_intermediates: int = 2) -> torch.Tensor:
    """
    Label sink nodes of scatter-gather patterns.
    A scatter-gather with sink v: there exists a source u and >= min_intermediates
    nodes w_i such that (u, w_i) and (w_i, v) are edges.
    """
    labels = torch.zeros(G.number_of_nodes(), dtype=torch.long)
    simple = nx.DiGraph(G)

    for v in simple.nodes():
        # Find all in-neighbours w of v
        in_nbrs_v = set(simple.predecessors(v))
        if len(in_nbrs_v) < min_intermediates:
            continue
        # For each pair of in-neighbours, check if they share a common predecessor u
        in_nbrs_list = list(in_nbrs_v)
        for i in range(len(in_nbrs_list)):
            preds_i = set(simple.predecessors(in_nbrs_list[i]))
            # Check if there's a u that is predecessor of >= min_intermediates in-nbrs of v
            count = 0
            for w in in_nbrs_list:
                if simple.has_edge(in_nbrs_list[i], w) or any(
                    simple.has_edge(u, w) for u in preds_i
                ):
                    pass
            # Simpler: find u -> w_1, u -> w_2, ..., w_i -> v for all i
            for u in preds_i:
                intermediates = [w for w in in_nbrs_v if simple.has_edge(u, w)]
                if len(intermediates) >= min_intermediates:
                    labels[v] = 1
                    break
            if labels[v] == 1:
                break

    return labels


def label_all_patterns(
    G: nx.MultiDiGraph,
    degree_threshold: int = 3
) -> dict:
    """
    Compute all pattern labels for a given graph.
    Returns a dict mapping pattern_name -> torch.LongTensor of shape [n_nodes].
    """
    n = G.number_of_nodes()
    labels = {
        "degree_in":    label_degree_in(G, degree_threshold),
        "degree_out":   label_degree_out(G, degree_threshold),
        "fan_in":       label_fan_in(G, degree_threshold),
        "fan_out":      label_fan_out(G, degree_threshold),
        "scatter_gather": label_scatter_gather(G),
    }
    # Only add cycle detection for small graphs (DFS is expensive)
    if n <= 300:
        for k in [3, 4]:
            labels[f"cycle_{k}"] = label_directed_cycle(G, k)
    return labels


# ─────────────────────────────────────────────
# 3.  Port Numbering for Directed Multigraphs
# ─────────────────────────────────────────────

def compute_port_numbers(G: nx.MultiDiGraph) -> dict:
    """
    Assign incoming and outgoing port numbers to each edge.
    Edges from/to the same node get the same port number, ordered by timestamp.
    
    Returns
    -------
    port_dict : dict mapping (u, v, key) -> (in_port, out_port)
    """
    # Sort edges by timestamp at each node
    # out_port: for node u, rank each outgoing neighbor by timestamp of first edge
    # in_port:  for node v, rank each incoming neighbor by timestamp of first edge

    out_neighbor_first_ts = defaultdict(dict)  # u -> {v: min_ts}
    in_neighbor_first_ts  = defaultdict(dict)  # v -> {u: min_ts}

    for u, v, key, data in G.edges(keys=True, data=True):
        ts = data.get('timestamp', 0)
        if v not in out_neighbor_first_ts[u] or ts < out_neighbor_first_ts[u][v]:
            out_neighbor_first_ts[u][v] = ts
        if u not in in_neighbor_first_ts[v] or ts < in_neighbor_first_ts[v][u]:
            in_neighbor_first_ts[v][u] = ts

    # Assign port numbers as rank in sorted order
    out_port_map = {}  # u -> {v: port_number}
    for u, nbrs in out_neighbor_first_ts.items():
        sorted_nbrs = sorted(nbrs.items(), key=lambda x: x[1])
        out_port_map[u] = {v: idx + 1 for idx, (v, _) in enumerate(sorted_nbrs)}

    in_port_map = {}  # v -> {u: port_number}
    for v, nbrs in in_neighbor_first_ts.items():
        sorted_nbrs = sorted(nbrs.items(), key=lambda x: x[1])
        in_port_map[v] = {u: idx + 1 for idx, (u, _) in enumerate(sorted_nbrs)}

    port_dict = {}
    for u, v, key in G.edges(keys=True):
        out_port = out_port_map.get(u, {}).get(v, 1)
        in_port  = in_port_map.get(v, {}).get(u, 1)
        port_dict[(u, v, key)] = (in_port, out_port)

    return port_dict


# ─────────────────────────────────────────────
# 4.  PyG Data Conversion
# ─────────────────────────────────────────────

def multigraph_to_pyg(
    G: nx.MultiDiGraph,
    labels: torch.Tensor,
    use_ports: bool = True,
    ego_id_node: int = -1
) -> Data:
    """
    Convert a NetworkX MultiDiGraph to a PyTorch Geometric Data object.

    Node features:
      - [1] initial constant feature
      - [1] ego ID flag (1 if this is the ego node, else 0)

    Edge features:
      - [2] (in_port, out_port) if use_ports else [1] (constant)

    Parameters
    ----------
    G            : input directed multigraph
    labels       : node-level label tensor
    use_ports    : whether to include port number edge features
    ego_id_node  : if >= 0, mark this node as the ego (centre) node
    """
    n = G.number_of_nodes()
    node_map = {v: i for i, v in enumerate(G.nodes())}

    # Node features
    x_base = torch.ones(n, 1)
    x_ego  = torch.zeros(n, 1)
    if ego_id_node >= 0 and ego_id_node in node_map:
        x_ego[node_map[ego_id_node]] = 1.0
    x = torch.cat([x_base, x_ego], dim=1)  # [n, 2]

    # Edges
    if use_ports:
        port_dict = compute_port_numbers(G)

    edge_list_fwd, edge_list_rev = [], []
    edge_attr_fwd, edge_attr_rev = [], []

    for u, v, key, data in G.edges(keys=True, data=True):
        ui, vi = node_map[u], node_map[v]
        edge_list_fwd.append([ui, vi])
        edge_list_rev.append([vi, ui])

        if use_ports:
            in_p, out_p = port_dict.get((u, v, key), (1, 1))
            edge_attr_fwd.append([float(in_p), float(out_p)])
            edge_attr_rev.append([float(out_p), float(in_p)])  # swap for reverse
        else:
            edge_attr_fwd.append([1.0, 0.0])
            edge_attr_rev.append([0.0, 1.0])

    if len(edge_list_fwd) == 0:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_attr  = torch.zeros(0, 3)
    else:
        # Combine forward + reverse edges; mark direction with extra feature
        fwd = torch.tensor(edge_list_fwd, dtype=torch.long).t()
        rev = torch.tensor(edge_list_rev, dtype=torch.long).t()
        edge_index = torch.cat([fwd, rev], dim=1)

        fwd_attr = torch.tensor(edge_attr_fwd)  # [E, 2]
        rev_attr = torch.tensor(edge_attr_rev)  # [E, 2]
        # Direction flag: 1 = forward, 0 = reverse
        fwd_flag = torch.ones(fwd_attr.shape[0], 1)
        rev_flag = torch.zeros(rev_attr.shape[0], 1)
        edge_attr = torch.cat(
            [torch.cat([fwd_attr, fwd_flag], dim=1),
             torch.cat([rev_attr, rev_flag], dim=1)],
            dim=0
        )  # [2E, 3]

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=labels,
        num_nodes=n
    )
