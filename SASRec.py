"""
SASRec_Model.py
===============
Assignment 2 – SASRec: Self-Attentive Sequential Recommendation
----------------------------------------------------------------
Architecture (per the original paper, Kang & McAuley 2018):
  1. Item Embedding Table          – learnable, (num_items+1) × hidden_size
  2. Positional Embedding Table    – learnable, max_seq_len × hidden_size
  3. N × Self-Attention Blocks, each containing:
       a. Multi-Head Causal Self-Attention  (future positions masked)
       b. Point-wise Feed-Forward Network   (two linear layers + GELU)
       c. Layer Normalization  (applied BEFORE each sub-layer — Pre-LN)
       d. Dropout              (after attention and after FFN)
  4. Final Layer Norm on the output sequence
  5. Prediction Head             – dot product of the last-position
                                   representation with candidate item embeddings

Reference: https://github.com/kang205/SASRec
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sub-module 1: Multi-Head Causal Self-Attention
# ---------------------------------------------------------------------------

class MultiHeadCausalAttention(nn.Module):
    """
    Standard scaled dot-product multi-head attention with a causal (upper-
    triangular) mask so that position i can only attend to positions ≤ i.

    Parameters
    ----------
    hidden_size  : model dimensionality (d_model)
    num_heads    : number of attention heads  (hidden_size must be divisible)
    dropout      : dropout probability applied to attention weights
    """

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_size % num_heads == 0, (
            f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
        )

        self.hidden_size = hidden_size
        self.num_heads   = num_heads
        self.head_dim    = hidden_size // num_heads
        self.scale       = math.sqrt(self.head_dim)

        # Fused Q, K, V projection
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Parameters
        ----------
        x            : (B, L, D)   input sequence
        padding_mask : (B, L)      True where position is a padding token

        Returns
        -------
        out          : (B, L, D)
        """
        B, L, D = x.shape
        H, d = self.num_heads, self.head_dim

        # Project and reshape → (B, H, L, d)
        Q = self.q_proj(x).view(B, L, H, d).transpose(1, 2)
        K = self.k_proj(x).view(B, L, H, d).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, d).transpose(1, 2)

        # Scaled dot-product attention scores: (B, H, L, L)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # --- Causal mask: position i cannot attend to position j > i ---
        # Shape: (1, 1, L, L)  — broadcast over batch and heads
        causal_mask = torch.triu(
            torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1
        ).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        # --- Padding mask: mask out positions that are pad tokens ---
        if padding_mask is not None:
            # padding_mask: (B, L) → (B, 1, 1, L)
            pad_mask = padding_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(pad_mask, float("-inf"))

        # Softmax + dropout
        attn_weights = F.softmax(scores, dim=-1)

        # Replace NaN caused by all-masked rows (pure padding sequences)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values: (B, H, L, d) → (B, L, D)
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(B, L, D)

        return self.out_proj(context)


# ---------------------------------------------------------------------------
# Sub-module 2: Point-wise Feed-Forward Network
# ---------------------------------------------------------------------------

class PointWiseFeedForward(nn.Module):
    """
    Two-layer MLP applied independently to each position:
        FFN(x) = GELU( x W_1 + b_1 ) W_2 + b_2

    The inner dimension is 4 × hidden_size (standard transformer convention).
    """

    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        inner_size = 4 * hidden_size
        self.fc1     = nn.Linear(hidden_size, inner_size)
        self.fc2     = nn.Linear(inner_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.act     = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.act(self.fc1(x))))


# ---------------------------------------------------------------------------
# Sub-module 3: One SASRec Transformer Block  (Pre-LN variant)
# ---------------------------------------------------------------------------

class SASRecBlock(nn.Module):
    """
    Single SASRec encoder block using Pre-Layer-Norm (LN before sub-layer),
    which is more stable to train than Post-LN:

        h = x + Dropout( Attention( LN(x) ) )
        y = h + Dropout( FFN( LN(h) ) )
    """

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1   = nn.LayerNorm(hidden_size, eps=1e-8)
        self.norm2   = nn.LayerNorm(hidden_size, eps=1e-8)
        self.attn    = MultiHeadCausalAttention(hidden_size, num_heads, dropout)
        self.ffn     = PointWiseFeedForward(hidden_size, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Self-attention sub-layer
        h = x + self.dropout(self.attn(self.norm1(x), padding_mask))
        # Feed-forward sub-layer
        y = h + self.dropout(self.ffn(self.norm2(h)))
        return y


# ---------------------------------------------------------------------------
# Full SASRec Model
# ---------------------------------------------------------------------------

class SASRec(nn.Module):
    """
    Self-Attentive Sequential Recommendation model.

    Parameters
    ----------
    num_items     : total number of unique items (padding index = 0)
    hidden_size   : embedding / model dimensionality
    max_seq_len   : maximum input sequence length
    num_blocks    : number of stacked SASRec transformer blocks
    num_heads     : number of attention heads per block
    dropout       : dropout rate (applied to embeddings, attention, FFN)

    Forward pass
    ------------
    Input : item_seq  (B, L)  – integer item ids, 0 = padding
    Output: logits    (B, num_items+1)  when no candidates given
            logits    (B, C)            when candidates (B, C) are given
    """

    def __init__(
        self,
        num_items:   int,
        hidden_size: int   = 64,
        max_seq_len: int   = 200,
        num_blocks:  int   = 2,
        num_heads:   int   = 1,
        dropout:     float = 0.2,
    ):
        super().__init__()

        self.num_items   = num_items
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len
        self.pad_idx     = 0            # item index 0 is always the padding token

        # ------------------------------------------------------------------
        # Embeddings
        # ------------------------------------------------------------------
        # Item embedding: index 0 is padding → padding_idx keeps it zeroed
        self.item_emb = nn.Embedding(
            num_items + 1, hidden_size, padding_idx=self.pad_idx
        )
        # Learnable positional embedding (one vector per position)
        self.pos_emb = nn.Embedding(max_seq_len + 1, hidden_size)

        self.emb_dropout = nn.Dropout(dropout)
        self.emb_norm    = nn.LayerNorm(hidden_size, eps=1e-8)

        # ------------------------------------------------------------------
        # Transformer blocks
        # ------------------------------------------------------------------
        self.blocks = nn.ModuleList([
            SASRecBlock(hidden_size, num_heads, dropout)
            for _ in range(num_blocks)
        ])

        # Final layer norm after all blocks (standard transformer practice)
        self.final_norm = nn.LayerNorm(hidden_size, eps=1e-8)

        # ------------------------------------------------------------------
        # Weight initialisation  (Xavier uniform, as in the original paper)
        # ------------------------------------------------------------------
        self._init_weights()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _get_padding_mask(self, item_seq: torch.Tensor) -> torch.Tensor:
        """
        Returns a boolean mask (B, L) that is True where item_seq == 0
        (i.e. padding positions).  Used to prevent attention to pad tokens.
        """
        return item_seq == self.pad_idx

    def _get_position_ids(self, item_seq: torch.Tensor) -> torch.Tensor:
        """
        Builds position indices [1, 2, ..., L] broadcast over the batch.
        Padding positions receive index 0 (their positional embedding is
        not meaningful but gets masked in attention anyway).
        """
        B, L = item_seq.shape
        # Positions 1..L for real tokens
        positions = torch.arange(1, L + 1, device=item_seq.device).unsqueeze(0)
        # Zero out positions that correspond to padding
        positions = positions * (item_seq != self.pad_idx).long()
        return positions   # (B, L)

    # ------------------------------------------------------------------
    # Encode: item_seq → sequence of contextual representations
    # ------------------------------------------------------------------

    def encode(self, item_seq: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of item sequences into hidden representations.

        Parameters
        ----------
        item_seq : (B, L)  integer item ids, 0 = padding

        Returns
        -------
        h : (B, L, D)  contextual representations for every position
        """
        padding_mask = self._get_padding_mask(item_seq)   # (B, L)
        pos_ids      = self._get_position_ids(item_seq)   # (B, L)

        # Sum of item and positional embeddings
        x = self.item_emb(item_seq) + self.pos_emb(pos_ids)  # (B, L, D)
        x = self.emb_norm(self.emb_dropout(x))

        # Stack of SASRec blocks
        for block in self.blocks:
            x = block(x, padding_mask)

        x = self.final_norm(x)
        return x   # (B, L, D)

    # ------------------------------------------------------------------
    # Forward: encode then score candidate items
    # ------------------------------------------------------------------

    def forward(
        self,
        item_seq:   torch.Tensor,
        candidates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        item_seq   : (B, L)    – padded input sequence
        candidates : (B, C)    – candidate item ids to score (optional).
                                 If None, scores all items.

        Returns
        -------
        logits : (B, C)  or  (B, num_items+1)
        """
        h = self.encode(item_seq)          # (B, L, D)
        seq_repr = h[:, -1, :]            # (B, D)  — representation at last position

        if candidates is not None:
            # Score only the given candidates
            # candidate_emb: (B, C, D)
            candidate_emb = self.item_emb(candidates)
            # Dot product: (B, C)
            logits = torch.bmm(candidate_emb, seq_repr.unsqueeze(-1)).squeeze(-1)
        else:
            # Score all items in the embedding table: (B, num_items+1)
            all_emb = self.item_emb.weight   # (num_items+1, D)
            logits  = torch.matmul(seq_repr, all_emb.T)

        return logits

    # ------------------------------------------------------------------
    # Convenience: predict the top-k items from the full item set
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_topk(self, item_seq: torch.Tensor, k: int = 20) -> torch.Tensor:
        """
        Return the indices of the top-k scored items (excluding padding token 0).

        Parameters
        ----------
        item_seq : (B, L)
        k        : number of top items to return

        Returns
        -------
        top_items : (B, k)  item indices sorted by descending score
        """
        logits = self.forward(item_seq)          # (B, num_items+1)
        logits[:, self.pad_idx] = float("-inf")  # exclude padding token
        return torch.topk(logits, k, dim=-1).indices   # (B, k)


# ---------------------------------------------------------------------------
# Sanity-check (run this file directly to verify shapes)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)

    # Hyperparameters matching a typical small experiment
    NUM_ITEMS   = 3533
    HIDDEN_SIZE = 64
    MAX_SEQ_LEN = 200
    NUM_BLOCKS  = 2
    NUM_HEADS   = 1
    DROPOUT     = 0.2
    BATCH_SIZE  = 4

    model = SASRec(
        num_items   = NUM_ITEMS,
        hidden_size = HIDDEN_SIZE,
        max_seq_len = MAX_SEQ_LEN,
        num_blocks  = NUM_BLOCKS,
        num_heads   = NUM_HEADS,
        dropout     = DROPOUT,
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters : {total_params:,}")
    print(model)
    print()

    # Fake batch: 4 sequences of length 200 with random item ids (some padding)
    seq = torch.randint(0, NUM_ITEMS + 1, (BATCH_SIZE, MAX_SEQ_LEN))
    seq[:, :50] = 0   # first 50 positions are padding

    # --- Full-item scoring ---
    logits_all = model(seq)
    print(f"Full-item logits shape  : {logits_all.shape}")   # (4, 3534)
    assert logits_all.shape == (BATCH_SIZE, NUM_ITEMS + 1)

    # --- Candidate scoring (e.g. 100 candidates per sequence) ---
    candidates = torch.randint(1, NUM_ITEMS + 1, (BATCH_SIZE, 100))
    logits_cand = model(seq, candidates)
    print(f"Candidate logits shape  : {logits_cand.shape}")  # (4, 100)
    assert logits_cand.shape == (BATCH_SIZE, 100)

    # --- Top-k prediction ---
    topk = model.predict_topk(seq, k=20)
    print(f"Top-20 prediction shape : {topk.shape}")         # (4, 20)
    assert topk.shape == (BATCH_SIZE, 20)

    print("\n✓  All shape checks passed.")
