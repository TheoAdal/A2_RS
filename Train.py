"""
Train.py  (fast version)
========================
Key speed improvements:
  1. Mixed precision training (torch.cuda.amp) — 2-3x faster on GPU
  2. Per-user sampling — one (context, target) pair per user per epoch
     instead of all 557K sliding window pairs. Reduces steps/epoch from
     ~2175 to ~24. The model still sees all users every epoch.
  3. Vectorised negative sampling and evaluation (unchanged)
"""

import os
import math
import time
import pickle
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from SASRec import SASRec


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Per-user sampling dataset
# ---------------------------------------------------------------------------

class SASRecSampleDataset(Dataset):
    """
    Each epoch, for every user we randomly pick one valid prediction
    position t in [1, len(train_seq)-1] and return:
        context : train_seq[max(0, t-max_seq_len) : t]  left-padded
        target  : train_seq[t]

    This gives exactly one sample per user per epoch (~6034 samples)
    instead of all 557K sliding window pairs, cutting steps/epoch by ~90x.
    The model still sees every user every epoch.
    """

    def __init__(self, train_seq: dict, max_seq_len: int = 200):
        self.users       = list(train_seq.keys())
        self.sequences   = [train_seq[u] for u in self.users]
        self.max_seq_len = max_seq_len
        self._sample()   # generate initial samples

    def _sample(self):
        """Resample one position per user. Call at the start of each epoch."""
        self.samples = []
        for seq in self.sequences:
            if len(seq) < 2:
                # Edge case: only one item, use it as both context seed and target
                padded = [0] * (self.max_seq_len - 1) + [seq[0]]
                self.samples.append((padded, seq[-1]))
                continue
            t       = random.randint(1, len(seq) - 1)
            context = seq[max(0, t - self.max_seq_len): t]
            padded  = [0] * (self.max_seq_len - len(context)) + context
            self.samples.append((padded, seq[t]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        padded, target = self.samples[idx]
        return (
            torch.tensor(padded,  dtype=torch.long),
            torch.tensor(target,  dtype=torch.long),
        )


# ---------------------------------------------------------------------------
# Eval dataset (unchanged)
# ---------------------------------------------------------------------------

class SASRecEvalDataset(Dataset):
    def __init__(self, users, contexts, targets, max_seq_len=200):
        self.users      = users
        self.contexts   = contexts
        self.targets    = targets
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        u   = self.users[idx]
        ctx = self.contexts[u][-self.max_seq_len:]
        pad = [0] * (self.max_seq_len - len(ctx)) + ctx
        return (
            torch.tensor(pad,              dtype=torch.long),
            torch.tensor(self.targets[u],  dtype=torch.long),
            u,
        )


# ---------------------------------------------------------------------------
# Negative sampling — vectorised
# ---------------------------------------------------------------------------

def sample_negatives(targets: torch.Tensor, num_items: int, num_neg: int = 1):
    B    = targets.size(0)
    negs = torch.randint(1, num_items + 1, (B, num_neg), device=targets.device)
    targets_exp = targets.unsqueeze(1).expand_as(negs)
    collision   = negs == targets_exp
    if collision.any():
        resampled = torch.randint(1, num_items + 1, (B, num_neg), device=targets.device)
        negs = torch.where(collision, resampled, negs)
    return negs


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def bce_loss(model, item_seq, targets, negatives):
    h        = model.encode(item_seq)
    seq_repr = h[:, -1, :]

    pos_emb   = model.item_emb(targets)
    pos_score = (seq_repr * pos_emb).sum(dim=-1)

    neg_emb   = model.item_emb(negatives)
    neg_score = torch.bmm(neg_emb, seq_repr.unsqueeze(-1)).squeeze(-1)

    loss_pos = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
    loss_neg = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
    return loss_pos + loss_neg


# ---------------------------------------------------------------------------
# Evaluation — vectorised
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, eval_loader, num_items, device, ks=[10, 20]):
    model.eval()
    metrics   = {f"Recall@{k}": 0.0 for k in ks}
    metrics.update({f"NDCG@{k}": 0.0 for k in ks})
    num_users = 0

    for seq, target, _ in eval_loader:
        seq    = seq.to(device)
        target = target.to(device)

        logits = model(seq)
        logits[:, 0] = float("-inf")

        target_scores = logits.gather(1, target.unsqueeze(1))
        ranks = (logits > target_scores).sum(dim=1) + 1

        for k in ks:
            metrics[f"Recall@{k}"] += (ranks <= k).float().sum().item()
            ndcg = torch.where(
                ranks <= k,
                1.0 / torch.log2(ranks.float() + 1),
                torch.zeros_like(ranks.float()),
            )
            metrics[f"NDCG@{k}"] += ndcg.sum().item()

        num_users += seq.size(0)

    for key in metrics:
        metrics[key] /= num_users
    return metrics


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    set_seed(args.seed)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"\nDevice : {device}")
    if use_amp:
        print(f"GPU    : {torch.cuda.get_device_name(0)}  [AMP enabled]")

    print(f"Loading data from: {args.data_path}")
    with open(args.data_path, "rb") as f:
        data = pickle.load(f)

    num_items = data["num_items"]
    users     = data["users"]
    print(f"num_items={num_items}  |  num_users={len(users)}\n")

    # Datasets
    train_dataset = SASRecSampleDataset(data["train_seq"], args.max_seq_len)
    val_dataset   = SASRecEvalDataset(users, data["val_context"],  data["val_target"],  args.max_seq_len)
    test_dataset  = SASRecEvalDataset(users, data["test_context"], data["test_target"], args.max_seq_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Model
    model = SASRec(
        num_items   = num_items,
        hidden_size = args.hidden_size,
        max_seq_len = args.max_seq_len,
        num_blocks  = args.num_blocks,
        num_heads   = args.num_heads,
        dropout     = args.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.num_epochs, eta_min=args.lr * 0.01
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_ndcg10     = -1.0
    best_epoch      = 0
    patience_count  = 0
    os.makedirs(args.save_dir, exist_ok=True)
    best_model_path = os.path.join(args.save_dir, "best_model.pt")
    history         = []

    print("\n" + "=" * 72)
    print(f"{'Epoch':>6} | {'Loss':>8} | {'V-R@10':>7} | {'V-R@20':>7} | "
          f"{'V-N@10':>7} | {'V-N@20':>7} | {'Time':>6}")
    print("=" * 72)

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        # Resample one position per user for this epoch
        train_dataset._sample()

        epoch_loss = 0.0
        t0         = time.time()

        for seq, target in train_loader:
            seq       = seq.to(device)
            target    = target.to(device)
            negatives = sample_negatives(target, num_items, args.num_neg)

            optimiser.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = bce_loss(model, seq, target, negatives)

            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimiser)
            scaler.update()

            epoch_loss += loss.item()

        scheduler.step()
        avg_loss   = epoch_loss / len(train_loader)
        epoch_time = time.time() - t0

        if epoch % args.eval_every == 0:
            val_metrics = evaluate(model, val_loader, num_items, device)
            print(
                f"{epoch:>6} | {avg_loss:>8.4f} | "
                f"{val_metrics['Recall@10']:>7.4f} | "
                f"{val_metrics['Recall@20']:>7.4f} | "
                f"{val_metrics['NDCG@10']:>7.4f} | "
                f"{val_metrics['NDCG@20']:>7.4f} | "
                f"{epoch_time:>5.1f}s"
            )
            history.append({"epoch": epoch, "loss": avg_loss, **val_metrics})

            if val_metrics["NDCG@10"] > best_ndcg10:
                best_ndcg10    = val_metrics["NDCG@10"]
                best_epoch     = epoch
                patience_count = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                patience_count += 1
                if patience_count >= args.patience:
                    print(f"\n⏹  Early stopping at epoch {epoch}. "
                          f"Best NDCG@10={best_ndcg10:.4f} at epoch {best_epoch}.")
                    break
        else:
            print(f"{epoch:>6} | {avg_loss:>8.4f} |       - |       - |"
                  f"       - |       - | {epoch_time:>5.1f}s")

    # Test
    print(f"\nLoading best model from epoch {best_epoch} ...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_metrics = evaluate(model, test_loader, num_items, device)

    print("\n" + "=" * 40)
    print("       FINAL TEST RESULTS")
    print("=" * 40)
    for metric, value in test_metrics.items():
        print(f"  {metric:<12} : {value:.4f}")
    print("=" * 40)

    history_path = os.path.join(args.save_dir, "training_history.pkl")
    with open(history_path, "wb") as f:
        pickle.dump({"history": history, "test_metrics": test_metrics, "args": vars(args)}, f)
    print(f"\nTraining history saved to: {history_path}")
    return test_metrics, history


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="SASRec – Fast Training")
    parser.add_argument("--data_path",   type=str,   default="./preprocessed/preprocessed_data.pkl")
    parser.add_argument("--save_dir",    type=str,   default="./checkpoints")
    parser.add_argument("--hidden_size", type=int,   default=64)
    parser.add_argument("--num_blocks",  type=int,   default=2)
    parser.add_argument("--num_heads",   type=int,   default=1)
    parser.add_argument("--max_seq_len", type=int,   default=200)
    parser.add_argument("--dropout",     type=float, default=0.2)
    parser.add_argument("--num_neg",     type=int,   default=1)
    parser.add_argument("--batch_size",  type=int,   default=256)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--num_epochs",  type=int,   default=200)
    parser.add_argument("--patience",    type=int,   default=20)
    parser.add_argument("--eval_every",  type=int,   default=5)
    parser.add_argument("--seed",        type=int,   default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
