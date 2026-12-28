"""Build molecular and training-set graphs for processed MIMIC-III visits."""

import argparse
from collections import Counter
import warnings

import dill
import networkx as nx
import numpy as np
from rdkit import Chem
from tqdm import tqdm

from src.data_loader import add_data_paths, load_inputs, read_pickle


def save(path, value, split="train"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        np.savez(path, matrix=value)
    else:
        with path.open("wb") as f:
            dill.dump(value, f)
    with path.with_name(path.name + ".meta").open("wb") as f:
        dill.dump({"source_split": split}, f)


def build_gm(atc3_to_smiles, med_voc):
    """Build atom features and adjacency matrices for each molecule."""
    gm_graphs = []
    atom_vocab = []

    def atom_idx(sym):
        if sym not in atom_vocab:
            atom_vocab.append(sym)
        return atom_vocab.index(sym)

    for midx in range(len(med_voc)):
        atc3 = med_voc.idx2word[midx]
        mols = []
        for smiles in atc3_to_smiles[atc3]:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            types = np.array([atom_idx(a.GetSymbol()) for a in mol.GetAtoms()], dtype=np.int64)
            adj = np.zeros((len(types), len(types)), dtype=np.int64)
            for b in mol.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                adj[i, j] = adj[j, i] = 1
            mols.append({"atom_types": types, "adj": adj})
        gm_graphs.append(mols)
    return gm_graphs, atom_vocab


def ges_edges(X, cols):
    """Use up to 30 codes per visit, ranked by frequency across training visits."""
    from causallearn.search.ScoreBased.GES import ges
    from causallearn.graph.Endpoint import Endpoint

    cap_pos = None
    if len(cols) > 30:
        freqs = X[:, cols].sum(axis=0)
        keep = np.argsort(-freqs, kind="stable")[:30]
        cap_pos = sorted(keep)
        cols = [cols[i] for i in cap_pos]
    sub = np.ascontiguousarray(X[:, cols], dtype=np.float64)
    if sub.shape[1] < 2 or sub.std(axis=0).min() == 0:
        return []
    try:
        record = ges(sub, maxP=3)
    except Exception as exc:
        warnings.warn(f"GES failed, using isolated nodes: {type(exc).__name__}")
        return []
    G = record["G"]
    edges = []
    for e in G.get_graph_edges():
        i = int(e.get_node1().get_name().lstrip("X")) - 1
        j = int(e.get_node2().get_name().lstrip("X")) - 1
        if cap_pos is not None:
            i, j = cap_pos[i], cap_pos[j]
        ep1, ep2 = e.get_endpoint1(), e.get_endpoint2()
        if ep1 == Endpoint.TAIL and ep2 == Endpoint.ARROW:
            edges.append((i, j))
        elif ep1 == Endpoint.ARROW and ep2 == Endpoint.TAIL:
            edges.append((j, i))
    return edges


def _edges_to_visit_graph(edges, d_codes, p_codes):
    """Separate diagnosis and procedure edges and remove cycles."""
    gd = nx.DiGraph()
    gp = nx.DiGraph()
    gd.add_nodes_from(d_codes)
    gp.add_nodes_from(p_codes)
    n_d = len(d_codes)
    for i, j in edges:
        if i < n_d and j < n_d:
            gd.add_edge(d_codes[i], d_codes[j])
        elif i >= n_d and j >= n_d:
            gp.add_edge(p_codes[i - n_d], p_codes[j - n_d])
    while not nx.is_directed_acyclic_graph(gd) and gd.number_of_edges() > 0:
        cyc = nx.find_cycle(gd, orientation="original")
        for s, t, _ in cyc:
            gd.remove_edge(s, t)
    while not nx.is_directed_acyclic_graph(gp) and gp.number_of_edges() > 0:
        cyc = nx.find_cycle(gp, orientation="original")
        for s, t, _ in cyc:
            gp.remove_edge(s, t)
    return {"diag": gd, "proc": gp}


def ate_effects(X, Y, n_a, n_cols):
    """Compute the difference in medication frequency with and without each code."""
    Xa = X[:, :n_a]
    Ya = Y[:, :n_cols]
    n = Xa.shape[0]
    n1 = Xa.sum(axis=0)
    n0 = n - n1
    ysum = Ya.sum(axis=0)
    C = Ya.T @ Xa
    p1 = C / np.where(n1 > 0, n1, 1.0)
    p0 = (ysum[:, None] - C) / np.where(n0 > 0, n0, 1.0)
    matrix = (p1 - p0).T
    matrix[(n1 == 0) | (n0 == 0), :] = 0.0
    return matrix


def _visit_matrices(train_records, n_diag, n_proc, n_med):
    """Build binary diagnosis, procedure and medication matrices for training visits."""
    visits = [adm for patient in train_records for adm in patient]
    n = len(visits)
    X_d = np.zeros((n, n_diag), dtype=np.float64)
    X_p = np.zeros((n, n_proc), dtype=np.float64)
    Y = np.zeros((n, n_med), dtype=np.float64)
    for i, adm in enumerate(visits):
        for d in adm[0]:
            X_d[i, d] = 1.0
        for p in adm[1]:
            X_p[i, p] = 1.0
        for m in adm[2]:
            Y[i, m] = 1.0
    return X_d, X_p, Y


def visit_graphs(train, X, n_diag):
    graphs = {}
    seen = {}
    for patient in tqdm(train, desc="Training graphs"):
        for diag, proc, _, _, visit_id in patient:
            key = (tuple(sorted(diag)), tuple(sorted(proc)))
            if key not in seen:
                codes = list(key[0]) + [n_diag + p for p in key[1]]
                seen[key] = _edges_to_visit_graph(ges_edges(X, codes), *key)
            graphs[visit_id] = seen[key]
    return graphs


def aggregate(graphs):
    result = {}
    for kind in ("diag", "proc"):
        counts = Counter(edge for g in graphs.values() for edge in g[kind].edges())
        graph = nx.DiGraph()
        for (a, b), count in counts.items():
            graph.add_nodes_from([a, b])
            if count >= 2:
                graph.add_edge(a, b)
        result[kind] = graph
    return result


def prepare(data, cache):
    train, _, _, voc, _, smiles = load_inputs(data)
    med = voc["med_voc"]
    mask = np.asarray(read_pickle(data / "ddi_mask_H.pkl"))
    if mask.ndim != 2 or mask.shape[0] != len(med):
        raise ValueError("Expected a medication by substructure matrix")
    if any((cache / sub).exists() for sub in ("graphs", "causal")):
        raise FileExistsError("Use a fresh cache directory to avoid overwriting graph caches.")
    molecules, atoms = build_gm(smiles, med)
    save(cache / "graphs/gm_molecules.pkl", {"gm_graphs": molecules, "atom_vocab": atoms}, "global")
    save(
        cache / "graphs/gs_fragments.pkl",
        {"H_norm": mask / np.maximum(mask.sum(1, keepdims=True), 1)},
        "global",
    )
    n_diag, n_proc = len(voc["diag_voc"]), len(voc["pro_voc"])
    diag, proc, meds = _visit_matrices(train, n_diag, n_proc, len(med))
    causal = cache / "causal"
    for name, X in (("dm", diag), ("pm", proc)):
        save(causal / f"effects_{name}.npz", ate_effects(X, meds, X.shape[1], len(med)))
    graphs = visit_graphs(train, np.hstack([diag, proc]).astype(np.float32), n_diag)
    save(causal / "visit_graphs.pkl", graphs)
    save(causal / "agg_graph.pkl", aggregate(graphs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_paths(parser)
    args = parser.parse_args()
    prepare(args.data.expanduser(), args.cache.expanduser())
