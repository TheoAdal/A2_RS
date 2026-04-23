"""
Data_Preprocessing.py
=====================
Assignment 2 – SASRec: Sequential Recommendation on MovieLens 1M
-----------------------------------------------------------------
Preprocessing pipeline:
  1. Load ratings.dat from the MovieLens 1M dataset
  2. Keep only ratings >= 4  (positive / implicit feedback)
  3. Sort each user's history chronologically by timestamp
  4. Filter out users with fewer than 5 interactions
  5. Re-index items to a contiguous range [1, num_items]
     (index 0 is reserved as the padding token)
  6. Leave-one-out split per user:
       - train : all interactions except the last two
       - val   : the second-to-last interaction
       - test  : the last interaction
  7. Build sliding-window input–target pairs for next-item prediction
  8. Save processed data and expose a DataLoader-ready Dataset class

Usage (standalone):
    python Data_Preprocessing.py --data_path /path/to/ml-1m/ratings.dat
"""

import os
import argparse
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# 1.  Raw data loading
# ---------------------------------------------------------------------------

def load_ratings(data_path: str) -> pd.DataFrame:
    """
    Load the MovieLens 1M ratings file (ratings.dat).

    Format: userId::movieId::rating::timestamp
    Returns a DataFrame with columns: [user_id, item_id, rating, timestamp]
    """
    print(f"[1/6] Loading ratings from: {data_path}")
    df = pd.read_csv(
        data_path,
        sep="::",
        engine="python",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    print(f"      Total records loaded : {len(df):,}")
    return df


# ---------------------------------------------------------------------------
# 2.  Convert explicit ratings → implicit feedback
# ---------------------------------------------------------------------------

def filter_positive_interactions(df: pd.DataFrame, min_rating: float = 4.0) -> pd.DataFrame:
    """
    Keep only ratings >= min_rating as positive interactions.
    Drop the rating column afterwards (no longer needed).
    """
    print(f"[2/6] Keeping ratings >= {min_rating} ...")
    df_pos = df[df["rating"] >= min_rating].copy()
    df_pos.drop(columns=["rating"], inplace=True)
    print(f"      Records after filtering : {len(df_pos):,}")
    return df_pos


# ---------------------------------------------------------------------------
# 3 & 4.  Build chronological sequences + filter short sequences
# ---------------------------------------------------------------------------

def build_user_sequences(df: pd.DataFrame, min_seq_len: int = 5) -> dict:
    """
    For every user, sort interactions by timestamp and collect item ids.
    Remove users whose sequence length is below min_seq_len.

    Returns
    -------
    user_seq : dict  {user_id (int) -> [item_id, ...] sorted by time}
    """
    print(f"[3/6] Sorting interactions chronologically per user ...")
    df_sorted = df.sort_values(["user_id", "timestamp"])

    user_seq = defaultdict(list)
    for row in df_sorted.itertuples(index=False):
        user_seq[row.user_id].append(row.item_id)

    # Drop duplicate items per user (keep first occurrence in time)
    user_seq = {u: list(dict.fromkeys(items)) for u, items in user_seq.items()}

    print(f"[4/6] Filtering users with fewer than {min_seq_len} interactions ...")
    before = len(user_seq)
    user_seq = {u: items for u, items in user_seq.items() if len(items) >= min_seq_len}
    after = len(user_seq)
    print(f"      Users before / after filter : {before:,} / {after:,}")
    return user_seq


# ---------------------------------------------------------------------------
# 5.  Re-index items
# ---------------------------------------------------------------------------

def reindex_items(user_seq: dict) -> tuple[dict, dict, int]:
    """
    Map original item ids to a contiguous integer range [1, num_items].
    Index 0 is reserved as the padding token.

    Returns
    -------
    user_seq_remapped : dict  {user_id -> [new_item_id, ...]}
    item2idx          : dict  {original_item_id -> new_item_id}
    num_items         : int   total number of unique items
    """
    print("[5/6] Re-indexing items (0 = padding token) ...")
    all_items = sorted({item for items in user_seq.values() for item in items})
    item2idx = {item: idx + 1 for idx, item in enumerate(all_items)}  # 1-indexed

    user_seq_remapped = {
        u: [item2idx[i] for i in items] for u, items in user_seq.items()
    }
    num_items = len(all_items)
    print(f"      Unique items : {num_items:,}")
    return user_seq_remapped, item2idx, num_items


# ---------------------------------------------------------------------------
# 6.  Leave-one-out split
# ---------------------------------------------------------------------------

def leave_one_out_split(user_seq: dict) -> tuple[dict, dict, dict]:
    """
    Leave-one-out split per user:
      train  : sequence[:-2]   (all but last two)
      val    : sequence[-2]    (second-to-last)  → single target item
      test   : sequence[-1]    (last)             → single target item

    Returns three dicts keyed by user_id.
    """
    print("[6/6] Applying leave-one-out split ...")
    train_seq, val_target, test_target = {}, {}, {}

    for user, items in user_seq.items():
        train_seq[user] = items[:-2]   # context seen during training
        val_target[user] = items[-2]   # item to predict at validation
        test_target[user] = items[-1]  # item to predict at test time

    # Sanity: remove users whose training sequence is empty after the split
    valid_users = [u for u in train_seq if len(train_seq[u]) > 0]
    train_seq   = {u: train_seq[u]   for u in valid_users}
    val_target  = {u: val_target[u]  for u in valid_users}
    test_target = {u: test_target[u] for u in valid_users}

    print(f"      Users with non-empty training sequences : {len(valid_users):,}")
    return train_seq, val_target, test_target


# ---------------------------------------------------------------------------
# 7.  Sliding-window input–target pairs (training)
# ---------------------------------------------------------------------------

def build_training_pairs(
    train_seq: dict,
    max_seq_len: int = 200,
) -> list[tuple[list[int], int]]:
    """
    From each user's training sequence, create every valid (context, target)
    pair using a sliding window approach:

        context = sequence[max(0, t - max_seq_len) : t]
        target  = sequence[t]

    for t in range(1, len(sequence)).

    The context is left-padded with 0s to length max_seq_len when needed.

    Returns
    -------
    pairs : list of (padded_context: List[int], target: int)
    """
    print(f"    Building training pairs (max_seq_len={max_seq_len}) ...")
    pairs = []
    for items in train_seq.values():
        for t in range(1, len(items)):
            context = items[max(0, t - max_seq_len): t]
            # Left-pad with zeros
            padded = [0] * (max_seq_len - len(context)) + context
            target = items[t]
            pairs.append((padded, target))
    print(f"      Total training pairs : {len(pairs):,}")
    return pairs


# ---------------------------------------------------------------------------
# 8.  Dataset classes
# ---------------------------------------------------------------------------

class SASRecTrainDataset(Dataset):
    """
    PyTorch Dataset for SASRec training.

    Each sample:
        seq    : LongTensor of shape (max_seq_len,)  – padded context
        target : LongTensor scalar                   – next item to predict
    """

    def __init__(self, pairs: list[tuple[list[int], int]]):
        self.seqs    = [torch.tensor(p[0], dtype=torch.long) for p in pairs]
        self.targets = [torch.tensor(p[1], dtype=torch.long) for p in pairs]

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return self.seqs[idx], self.targets[idx]


class SASRecEvalDataset(Dataset):
    """
    PyTorch Dataset for SASRec validation / test evaluation.

    For each user we expose:
        seq    : LongTensor (max_seq_len,)  – the training context
                 padded and truncated to max_seq_len
        target : LongTensor scalar          – the held-out item (val or test)
        user   : int                        – user id (for bookkeeping)

    The training context used for validation is train_seq[u].
    The training context used for testing  is train_seq[u] + [val_target[u]].
    """

    def __init__(
        self,
        users: list[int],
        contexts: dict[int, list[int]],   # {user_id -> context sequence}
        targets:  dict[int, int],          # {user_id -> target item}
        max_seq_len: int = 200,
    ):
        self.users   = users
        self.contexts = contexts
        self.targets  = targets
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        u = self.users[idx]
        ctx = self.contexts[u]
        # Truncate + pad
        ctx = ctx[-self.max_seq_len:]
        padded = [0] * (self.max_seq_len - len(ctx)) + ctx
        seq    = torch.tensor(padded, dtype=torch.long)
        target = torch.tensor(self.targets[u], dtype=torch.long)
        return seq, target, u


# ---------------------------------------------------------------------------
# Master preprocessing function
# ---------------------------------------------------------------------------

def preprocess(
    data_path: str,
    min_rating: float   = 4.0,
    min_seq_len: int    = 5,
    max_seq_len: int    = 200,
    save_dir: str       = "./preprocessed",
) -> dict:
    """
    Full preprocessing pipeline.  Returns a dict with:
        "num_items"    : int
        "item2idx"     : dict
        "train_seq"    : dict  {user_id -> training sequence}
        "val_target"   : dict  {user_id -> val target item}
        "test_target"  : dict  {user_id -> test target item}
        "train_pairs"  : list of (padded_context, target)
        "val_context"  : dict  {user_id -> context to use for val prediction}
        "test_context" : dict  {user_id -> context to use for test prediction}
        "users"        : list  all user ids
    """
    # --- steps 1–6 ---
    df              = load_ratings(data_path)
    df              = filter_positive_interactions(df, min_rating)
    user_seq_raw    = build_user_sequences(df, min_seq_len)
    user_seq, item2idx, num_items = reindex_items(user_seq_raw)
    train_seq, val_target, test_target = leave_one_out_split(user_seq)

    # --- training pairs ---
    train_pairs = build_training_pairs(train_seq, max_seq_len)

    # --- evaluation contexts ---
    # Validation  : context = train_seq[u]
    # Test        : context = train_seq[u] + [val_target[u]]
    users = sorted(train_seq.keys())
    val_context  = {u: train_seq[u]                          for u in users}
    test_context = {u: train_seq[u] + [val_target[u]]        for u in users}

    result = {
        "num_items"    : num_items,
        "item2idx"     : item2idx,
        "train_seq"    : train_seq,
        "val_target"   : val_target,
        "test_target"  : test_target,
        "train_pairs"  : train_pairs,
        "val_context"  : val_context,
        "test_context" : test_context,
        "users"        : users,
    }

    # --- save to disk ---
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "preprocessed_data.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(result, f)
    print(f"\n✓  Preprocessed data saved to: {out_path}")
    print(f"   num_items  = {num_items:,}")
    print(f"   num_users  = {len(users):,}")
    print(f"   train pairs= {len(train_pairs):,}")
    return result


# ---------------------------------------------------------------------------
# DataLoader factory (convenience helper for the rest of the project)
# ---------------------------------------------------------------------------

def get_dataloaders(
    data: dict,
    max_seq_len: int    = 200,
    batch_size: int     = 256,
    num_workers: int    = 4,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build and return (train_loader, val_loader, test_loader).
    """
    train_dataset = SASRecTrainDataset(data["train_pairs"])
    val_dataset   = SASRecEvalDataset(
        data["users"], data["val_context"],  data["val_target"],  max_seq_len
    )
    test_dataset  = SASRecEvalDataset(
        data["users"], data["test_context"], data["test_target"], max_seq_len
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Quick statistics helper
# ---------------------------------------------------------------------------

def print_stats(data: dict):
    """Print a brief summary of the preprocessed dataset."""
    lengths = [len(seq) for seq in data["train_seq"].values()]
    print("\n=== Dataset Statistics ===")
    print(f"  Unique users         : {len(data['users']):,}")
    print(f"  Unique items         : {data['num_items']:,}")
    print(f"  Training pairs       : {len(data['train_pairs']):,}")
    print(f"  Avg train seq length : {np.mean(lengths):.1f}")
    print(f"  Min train seq length : {np.min(lengths)}")
    print(f"  Max train seq length : {np.max(lengths)}")
    print("==========================\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SASRec – Data Preprocessing")
    parser.add_argument(
        "--data_path",
        type=str,
        default="./ratings.dat",
        help="Path to the MovieLens 1M ratings.dat file",
    )
    parser.add_argument(
        "--min_rating",
        type=float,
        default=4.0,
        help="Minimum rating to treat as a positive interaction (default: 4.0)",
    )
    parser.add_argument(
        "--min_seq_len",
        type=int,
        default=5,
        help="Minimum number of interactions per user (default: 5)",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=200,
        help="Maximum sequence length fed to SASRec (default: 200)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./preprocessed",
        help="Directory to save the preprocessed data (default: ./preprocessed)",
    )
    args = parser.parse_args()

    data = preprocess(
        data_path   = args.data_path,
        min_rating  = args.min_rating,
        min_seq_len = args.min_seq_len,
        max_seq_len = args.max_seq_len,
        save_dir    = args.save_dir,
    )
    print_stats(data)
