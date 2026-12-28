"""Compute each visit once, then resample patients with replacement."""

import numpy as np
import torch
from tqdm import tqdm

from src.data_loader import batches
from src.metrics import ddi_rate_score, multi_label_metric, multihot

METRICS = ("Jaccard", "Precision", "Recall", "F1", "PRAUC", "DDI", "AvgMeds")


@torch.no_grad()
def rebuild_memory(model, train, batch_size):
    model.eval()
    for samples, targets, owners in tqdm(batches(train, batch_size), desc="Train memory"):
        model(samples, owners)
        model.module_b.record_pat_sim(targets, owners)
    model.module_b.rebuild_pat_sim_table()


@torch.no_grad()
def evaluate(model, records, offset, ddi, batch_size, *, bootstrap=False):
    model.eval()
    visits = [[] for _ in records]
    for samples, targets, owners in tqdm(batches(records, batch_size, offset), desc="Evaluation"):
        scores, _ = model(samples, owners)
        probs = scores.sigmoid().cpu().numpy()
        for prob, meds, pid in zip(probs, targets, owners):
            prediction = prob >= 0.5
            metrics = multi_label_metric(multihot(meds, len(prob)), prob)
            visits[pid - offset].append(
                (*metrics, ddi_rate_score(ddi, prediction), float(prediction.sum()))
            )
    if not bootstrap:
        return np.mean(np.concatenate(visits), axis=0)
    rng = np.random.RandomState(0)
    rounds = []
    for _ in range(10):
        indices = rng.choice(len(visits), size=max(1, int(len(visits) * 0.8)), replace=True)
        rounds.append(np.mean(np.concatenate([visits[i] for i in indices]), axis=0))
    return np.mean(rounds, axis=0), np.std(rounds, axis=0)
