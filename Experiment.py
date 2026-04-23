"""
Experiment.py  (fast version)
==============================
Uses the same speed improvements as Train.py:
  - Mixed precision (AMP)
  - Per-user sampling (one sample per user per epoch)
  - Resume: skips configs whose results already exist in results.csv
"""

import os
import csv
import time
import pickle
import argparse
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn

from Train import (
    set_seed, SASRecSampleDataset, SASRecEvalDataset,
    sample_negatives, bce_loss, evaluate,
)
from SASRec import SASRec
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    name:        str
    group:       str
    hidden_size: int   = 64
    num_blocks:  int   = 2
    num_heads:   int   = 1
    max_seq_len: int   = 200
    dropout:     float = 0.2
    lr:          float = 1e-3
    batch_size:  int   = 256
    num_neg:     int   = 1
    num_epochs:  int   = 200
    patience:    int   = 20
    eval_every:  int   = 5
    seed:        int   = 42


def get_configs(num_epochs, patience, eval_every):
    shared = dict(num_epochs=num_epochs, patience=patience, eval_every=eval_every)
    return [
        # Baseline
        ExperimentConfig("Baseline",   "baseline",    64,  2, 1, 200, **shared),
        # num_blocks
        ExperimentConfig("Blocks=1",   "num_blocks",  64,  1, 1, 200, **shared),
        ExperimentConfig("Blocks=3",   "num_blocks",  64,  3, 1, 200, **shared),
        ExperimentConfig("Blocks=4",   "num_blocks",  64,  4, 1, 200, **shared),
        # hidden_size
        ExperimentConfig("Hidden=32",  "hidden_size", 32,  2, 1, 200, **shared),
        ExperimentConfig("Hidden=128", "hidden_size", 128, 2, 1, 200, **shared),
        ExperimentConfig("Hidden=256", "hidden_size", 256, 2, 1, 200, **shared),
        # num_heads
        ExperimentConfig("Heads=2",    "num_heads",   64,  2, 2, 200, **shared),
        ExperimentConfig("Heads=4",    "num_heads",   64,  2, 4, 200, **shared),
        ExperimentConfig("Heads=8",    "num_heads",   64,  2, 8, 200, **shared),
        # max_seq_len
        ExperimentConfig("SeqLen=20",  "max_seq_len", 64,  2, 1,  20, **shared),
        ExperimentConfig("SeqLen=50",  "max_seq_len", 64,  2, 1,  50, **shared),
        ExperimentConfig("SeqLen=100", "max_seq_len", 64,  2, 1, 100, **shared),
    ]


# ---------------------------------------------------------------------------
# Resume: load already-completed configs from CSV
# ---------------------------------------------------------------------------

def load_existing_results(csv_path: str) -> tuple[list[dict], set[str]]:
    if not os.path.exists(csv_path):
        return [], set()
    results, done = [], set()
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Cast numeric fields back
            for k in row:
                try:
                    row[k] = int(row[k])
                except ValueError:
                    try:
                        row[k] = float(row[k])
                    except ValueError:
                        pass
            results.append(row)
            done.add(row["name"])
    return results, done


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_experiment(cfg, data, device, save_dir):
    set_seed(cfg.seed)

    run_name  = cfg.name.replace("=", "")
    ckpt_path = os.path.join(save_dir, f"{run_name}_best.pt")
    num_items = data["num_items"]
    users     = data["users"]
    use_amp   = device.type == "cuda"

    train_dataset = SASRecSampleDataset(data["train_seq"], cfg.max_seq_len)
    val_dataset   = SASRecEvalDataset(users, data["val_context"],  data["val_target"],  cfg.max_seq_len)
    test_dataset  = SASRecEvalDataset(users, data["test_context"], data["test_target"], cfg.max_seq_len)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model = SASRec(
        num_items   = num_items,
        hidden_size = cfg.hidden_size,
        max_seq_len = cfg.max_seq_len,
        num_blocks  = cfg.num_blocks,
        num_heads   = cfg.num_heads,
        dropout     = cfg.dropout,
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=cfg.num_epochs, eta_min=cfg.lr * 0.01
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_ndcg10    = -1.0
    best_epoch     = 0
    patience_count = 0
    t_start        = time.time()

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        train_dataset._sample()   # resample one position per user

        for seq, target in train_loader:
            seq       = seq.to(device)
            target    = target.to(device)
            negatives = sample_negatives(target, num_items, cfg.num_neg)

            optimiser.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = bce_loss(model, seq, target, negatives)

            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimiser)
            scaler.update()

        scheduler.step()

        if epoch % cfg.eval_every == 0:
            val_metrics = evaluate(model, val_loader, num_items, device)
            ndcg10      = val_metrics["NDCG@10"]
            if ndcg10 > best_ndcg10:
                best_ndcg10    = ndcg10
                best_epoch     = epoch
                patience_count = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_count += 1
                if patience_count >= cfg.patience:
                    break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_metrics = evaluate(model, test_loader, num_items, device)
    total_time   = time.time() - t_start

    return {
        **asdict(cfg),
        **{f"test_{k}": v for k, v in test_metrics.items()},
        "best_val_ndcg10":    best_ndcg10,
        "best_epoch":         best_epoch,
        "total_time_seconds": round(total_time, 1),
        "num_params":         sum(p.numel() for p in model.parameters()),
    }


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

METRIC_COLS = ["test_Recall@10", "test_Recall@20", "test_NDCG@10", "test_NDCG@20"]
SHORT        = {"test_Recall@10": "R@10", "test_Recall@20": "R@20",
                "test_NDCG@10":   "N@10", "test_NDCG@20":   "N@20"}


def print_table(results):
    hdr = (f"{'Name':<14} {'Group':<12} {'Blk':>4} {'Hid':>5} "
           f"{'Hds':>4} {'Seq':>5} | "
           + "  ".join(f"{SHORT[c]:>8}" for c in METRIC_COLS)
           + f"  {'Ep':>5}  {'Time':>8}")
    sep = "-" * len(hdr)
    print("\n" + sep)
    print(hdr)
    print(sep)
    cur_group = None
    for r in results:
        grp = r.get("group", "")
        if grp != cur_group:
            if cur_group is not None:
                print()
            cur_group = grp
        m = "  ".join(f"{float(r[c]):>8.4f}" for c in METRIC_COLS)
        print(f"{str(r['name']):<14} {grp:<12} {int(r['num_blocks']):>4} "
              f"{int(r['hidden_size']):>5} {int(r['num_heads']):>4} "
              f"{int(r['max_seq_len']):>5} | {m}  "
              f"{int(r['best_epoch']):>5}  {float(r['total_time_seconds']):>7.1f}s")
    print(sep)
    best = max(results, key=lambda r: float(r["test_NDCG@10"]))
    print(f"\n🏆  Best: '{best['name']}'  "
          f"N@10={float(best['test_NDCG@10']):.4f}  "
          f"R@10={float(best['test_Recall@10']):.4f}")


def save_csv(results, path):
    if not results:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}  [AMP enabled]")

    print(f"\nLoading data from: {args.data_path}")
    with open(args.data_path, "rb") as f:
        data = pickle.load(f)

    os.makedirs(args.save_dir, exist_ok=True)
    csv_path = os.path.join(args.save_dir, "results.csv")

    # Load any previously completed results
    results, done_names = load_existing_results(csv_path)
    if done_names:
        print(f"\nResuming — already completed: {sorted(done_names)}")

    configs = get_configs(args.num_epochs, args.patience, args.eval_every)
    if args.quick:
        configs = [c for c in configs if c.group in ("baseline", "num_blocks")]
        print("Quick mode: baseline + num_blocks only.\n")

    for idx, cfg in enumerate(configs, 1):
        # Skip if already done
        if cfg.name in done_names:
            print(f"[{idx}/{len(configs)}] Skipping '{cfg.name}' (already completed)")
            continue

        print(f"\n[{idx}/{len(configs)}] {cfg.name}  "
              f"(blocks={cfg.num_blocks}, hidden={cfg.hidden_size}, "
              f"heads={cfg.num_heads}, seqlen={cfg.max_seq_len})")
        print("-" * 55)

        result = run_experiment(cfg, data, device, args.save_dir)
        results.append(result)

        print(f"  → R@10={result['test_Recall@10']:.4f}  "
              f"R@20={result['test_Recall@20']:.4f}  "
              f"N@10={result['test_NDCG@10']:.4f}  "
              f"N@20={result['test_NDCG@20']:.4f}  "
              f"(epoch={result['best_epoch']}, {result['total_time_seconds']}s)")

        save_csv(results, csv_path)
        print(f"  Results saved to: {csv_path}")

    print_table(results)

    with open(os.path.join(args.save_dir, "results.pkl"), "wb") as f:
        pickle.dump(results, f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SASRec – Fast Experiment Runner")
    parser.add_argument("--data_path",  type=str, default="./preprocessed/preprocessed_data.pkl")
    parser.add_argument("--save_dir",   type=str, default="./experiments")
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--patience",   type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--quick",      action="store_true")
    args = parser.parse_args()
    main(args)
