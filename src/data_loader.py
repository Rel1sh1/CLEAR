"""Load processed MIMIC-III records and split them by patient."""

from pathlib import Path
from types import SimpleNamespace

import dill
import numpy as np
import torch

from src.models.integrated_model import CLEAR

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def add_data_paths(parser):
    parser.add_argument(
        "--data", type=Path, default=PROJECT_ROOT / "data",
        help="Processed MIMIC-III files (default: data/)",
    )
    parser.add_argument(
        "--cache", type=Path, default=PROJECT_ROOT / "cache",
        help="Graph cache (default: cache/)",
    )


class Voc:
    def __len__(self):
        return len(self.idx2word)


class InputReader(dill.Unpickler):
    def find_class(self, module, name):
        if name == "Voc":
            return Voc
        return super().find_class(module, name)


def read_pickle(path):
    with path.open("rb") as handle:
        return InputReader(handle).load()


def load_smiles(folder, med_voc):
    """Look up SMILES by ATC3 code in medication vocabulary order."""
    path = folder / "atc3toSMILES.pkl"
    if not path.is_file() and (folder / "idx2SMILES.pkl").is_file():
        path = folder / "idx2SMILES.pkl"
    mapping = read_pickle(path)
    if not isinstance(mapping, dict) or not all(isinstance(k, str) for k in mapping):
        raise ValueError(f"{path.name} must use ATC3 codes as keys, not medication indices.")
    molecules = {}
    for i in range(len(med_voc)):
        code = med_voc.idx2word[i]
        values = mapping.get(code)
        if not isinstance(values, (list, tuple, set, frozenset)) or not values:
            raise ValueError(f"{path.name} needs a nonempty SMILES collection for ATC3 {code}.")
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError(f"Invalid SMILES value for ATC3 {code}.")
        molecules[code] = sorted(values) if isinstance(values, (set, frozenset)) else list(values)
    return molecules


def load_inputs(folder):
    records = read_pickle(folder / "records_final.pkl")
    voc = read_pickle(folder / "voc_final.pkl")
    ddi = np.asarray(read_pickle(folder / "ddi_A_final.pkl"))
    molecules = load_smiles(folder, voc["med_voc"])
    visit_id = 0
    for patient in records:
        for i, visit in enumerate(patient):
            patient[i] = [list(visit[0]), list(visit[1]), list(visit[2]), visit[3], visit_id]
            visit_id += 1
    n = len(records)
    a = 2 * n // 3
    b = a + (n - a) // 2
    if a == b or b == n:
        raise ValueError("Need nonempty train, test and validation splits")
    return records[:a], records[a:b], records[b:], voc, ddi, molecules


def batches(records, size, offset=0):
    samples, targets, owners = [], [], []
    for pid, patient in enumerate(records, start=offset):
        for i, visit in enumerate(patient):
            samples.append((patient[:i], visit[0], visit[1]))
            targets.append(visit[2])
            owners.append(pid)
            if len(samples) == size:
                yield samples, targets, owners
                samples, targets, owners = [], [], []
    if samples:
        yield samples, targets, owners


def load_cache(path, split="train"):
    meta = read_pickle(path.with_name(path.name + ".meta"))
    if meta.get("source_split") != split:
        raise ValueError(f"Expected {split} provenance for {path}")
    if path.suffix == ".npz":
        with np.load(path) as data:
            return torch.as_tensor(data["matrix"], dtype=torch.float32)
    return read_pickle(path)


def projection_matrix(smiles, vocab):
    """Keep first-occurrence order across the medication vocabulary."""
    columns = {}
    pairs = []
    for i in range(len(vocab)):
        for molecule in smiles[vocab.idx2word[i]]:
            pairs.append((i, columns.setdefault(molecule, len(columns))))
    projection = np.zeros((len(vocab), len(columns)), dtype=np.float32)
    for row, col in pairs:
        projection[row, col] = 1
    return projection


def build_model(cache, voc, ddi, smiles, device):
    causal = cache / "causal"
    graphs = cache / "graphs"
    artifacts = SimpleNamespace(
        visit_graphs=load_cache(causal / "visit_graphs.pkl"),
        agg=load_cache(causal / "agg_graph.pkl"),
        diag=load_cache(causal / "effects_dm.npz"),
        proc=load_cache(causal / "effects_pm.npz"),
    )
    sizes = tuple(len(voc[k]) for k in ("diag_voc", "pro_voc", "med_voc"))
    return CLEAR(
        sizes,
        ddi,
        artifacts,
        load_cache(graphs / "gm_molecules.pkl", "global"),
        load_cache(graphs / "gs_fragments.pkl", "global"),
        projection_matrix(smiles, voc["med_voc"]),
        device,
    ).to(device)
