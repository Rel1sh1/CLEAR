"""Training with BCE, multilabel margin and DDI penalties."""

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.data_loader import batches
from src.eval import evaluate


def loss_fn(scores, interactions, targets):
    labels = torch.zeros_like(scores)
    indices = torch.full_like(scores, -1, dtype=torch.long)
    for i, meds in enumerate(targets):
        labels[i, meds] = 1
        indices[i, : len(meds)] = torch.as_tensor(meds, device=scores.device)
    bce = F.binary_cross_entropy_with_logits(scores, labels, reduction="none").mean(-1)
    margin = F.multilabel_margin_loss(scores.sigmoid(), indices, reduction="none")
    return (0.95 * bce + 0.05 * margin + 0.0005 * interactions).mean()


def train_model(model, train, validation, offset, ddi, args):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    best, best_epoch = -1, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for samples, targets, owners in tqdm(batches(train, args.batch_size), desc="Training"):
            optimizer.zero_grad(set_to_none=True)
            scores, interactions = model(samples, owners)
            loss = loss_fn(scores, interactions, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            model.module_b.record_pat_sim(targets, owners)
            total += loss.item() * len(samples)
            count += len(samples)
        # All batches in an epoch see the same snapshot. Validation never writes to it.
        model.module_b.rebuild_pat_sim_table()
        jac = evaluate(model, validation, offset, ddi, args.batch_size)[0]
        print(f"Epoch {epoch}  loss {total / count:.6f}  validation Jaccard {jac:.6f}")
        if jac > best:
            best, best_epoch = jac, epoch
            torch.save(model.state_dict(), args.output)
        elif args.patience and epoch - best_epoch >= args.patience:
            break
    print(f"Best epoch {best_epoch}  validation Jaccard {best:.6f}")
