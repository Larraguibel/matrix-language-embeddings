#!/usr/bin/env python3
"""BERT-based training to learn 27x27 matrix embeddings for texts.

This script fine-tunes a BERT encoder with a small projection head that maps
[CLS] (or pooled) embeddings to a 27x27 matrix (729 dims). It uses a simple
self-supervised, in-batch NT-Xent contrastive loss by creating two stochastic
"views" of each input via model dropout and token masking.

The result is a model that, given a text, returns a (27, 27) embedding matrix.

Notes
-----
- Uses Hugging Face `transformers`.
- Contrastive learning is chosen to directly shape the matrix space. You can
  switch to supervised labels with TripletLoss if you have them.
- The learned matrices can be flattened to 729-d vectors when needed.

Run
---
python bert_matrix_embeddings_27x27.py \
  --corpus data/corpus.txt \
  --output_dir runs/matrix_27x27 \
  --epochs 3 --batch_size 32 --lr 2e-5

Then, to export embeddings for a file (one text per line):
python bert_matrix_embeddings_27x27.py \
  --corpus data/corpus.txt \
  --output_dir runs/matrix_27x27 \
  --export_embeddings data/corpus.txt \
  --export_path runs/matrix_27x27/embeddings.npy

"""

from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig


# ------------------------------
# Utilities
# ------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def str_present(s: str) -> bool:
    return s is not None and len(s) > 0

def exists(path: str) -> bool:
    return path is not None and len(path) > 0


# ------------------------------
# Dataset
# ------------------------------

class CorpusDataset(Dataset):
    """Simple corpus: one text per line.

    Parameters
    ----------
    path : str
        Path to the text file.
    min_len : int, optional
        Minimum length (in characters) to keep a line, by default 3.
    """

    def __init__(self, path: str, min_len: int = 3) -> None:
        with open(path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f]
        self.texts = [ln for ln in lines if len(ln) >= min_len]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {"text": self.texts[idx]}


@dataclass
class Collator:
    """Tokenization collator for batching.

    Parameters
    ----------
    tokenizer : transformers.PreTrainedTokenizer
        Tokenizer.
    max_length : int
        Max token length.
    mlm_prob : float
        Probability for masked-LM style token masking to create a view.
    """

    tokenizer: Any
    max_length: int = 128
    mlm_prob: float = 0.12

    def _mask_tokens(self, input_ids: torch.Tensor, special_tokens_mask: torch.Tensor | None) -> torch.Tensor:
        # special_tokens_mask puede venir como None: en ese caso, no mascar especiales.
        probability_matrix = torch.full_like(input_ids, fill_value=0, dtype=torch.float)
        probability_matrix += self.mlm_prob
        if special_tokens_mask is not None:
            probability_matrix = probability_matrix * (~special_tokens_mask.bool())
        # Muestreamos qué posiciones se mascarán
        masked_indices = torch.bernoulli(probability_matrix).bool()

        # 80% -> [MASK]
        p = torch.rand_like(input_ids, dtype=torch.float)
        indices_replaced = masked_indices & (p < 0.8)
        input_ids[indices_replaced] = self.tokenizer.mask_token_id

        # 10% -> token aleatorio
        indices_random = masked_indices & ~indices_replaced & (p >= 0.8) & (p < 0.9)
        random_tokens = torch.randint(low=0, high=len(self.tokenizer), size=input_ids.shape, device=input_ids.device)
        input_ids[indices_random] = random_tokens[indices_random]
        # 10% restante -> queda igual
        return input_ids

    def __call__(self, batch):
        try:
            # Acepta lista de dicts {"text": ...} o lista de strings
            if isinstance(batch, list) and len(batch) > 0 and isinstance(batch[0], dict):
                texts = [b["text"] for b in batch]
            elif isinstance(batch, list) and len(batch) > 0 and isinstance(batch[0], str):
                texts = batch
            else:
                raise ValueError("Batch debe ser lista de dicts {'text': ...} o lista de strings.")

            enc = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
                return_special_tokens_mask=True,   # pedimos máscara si el tokenizer la soporta
            )
            enc2 = {k: v.clone() for k, v in enc.items()}

            # Fallback si por alguna razón no vino la máscara
            special_mask = enc2.get("special_tokens_mask", None)
            if isinstance(special_mask, torch.Tensor) and special_mask.dtype != torch.bool:
                special_mask = special_mask.bool()

            if self.mlm_prob and self.mlm_prob > 0:
                enc2["input_ids"] = self._mask_tokens(enc2["input_ids"], special_mask)

            # Limpieza: no necesitas cargar special_tokens_mask a la etapa siguiente
            enc.pop("special_tokens_mask", None)
            enc2.pop("special_tokens_mask", None)

            return {"view1": enc, "view2": enc2}
        except Exception as e:
            # Log explícito para que si algo falla no devuelva None en silencio
            import traceback, sys
            print("[Collator ERROR]", e, file=sys.stderr)
            traceback.print_exc()
            # Propaga la excepción para que DataLoader la muestre
            raise



# ------------------------------
# Model
# ------------------------------

class BertMatrixEncoder(nn.Module):
    """BERT encoder + projection to a 27x27 matrix.

    Parameters
    ----------
    model_name : str
        Hugging Face model id (e.g., 'bert-base-uncased').
    freeze_bert : bool, optional
        If True, only train the projection head, by default False.
    use_cls : bool, optional
        If True, use CLS token embedding; else use mean pooling.
    """

    def __init__(self, model_name: str, freeze_bert: bool = False, use_cls: bool = True) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden = self.config.hidden_size
        self.use_cls = use_cls
        self.proj = nn.Linear(self.hidden, 27 * 27)
        self.norm = nn.LayerNorm(27 * 27)

        if freeze_bert:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def _mean_pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    def forward(self, **enc_kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Returns
        -------
        matrix : torch.Tensor
            Shape (B, 27, 27)
        flat : torch.Tensor
            Shape (B, 729), flattened matrix (normalized)
        """
        out = self.encoder(**enc_kwargs, return_dict=True)
        if self.use_cls:
            # Use pooled CLS if available, else take first token
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                pooled = out.pooler_output  # (B, H)
            else:
                pooled = out.last_hidden_state[:, 0]
        else:
            pooled = self._mean_pool(out.last_hidden_state, enc_kwargs["attention_mask"])  # (B, H)

        flat = self.norm(self.proj(pooled))  # (B, 729)
        matrix = flat.view(-1, 27, 27)
        return matrix, flat


# ------------------------------
# Loss (NT-Xent / InfoNCE)
# ------------------------------

# ------------------------------
# Matrix similarities
# ------------------------------

def matrix_frobenius_cosine(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine-like similarity for matrices using Frobenius inner product.

    A: (N, 27, 27), B: (M, 27, 27)
    Returns (N, M) matrix S where S[i,j] = <A_i, B_j>_F / (||A_i||_F ||B_j||_F)
    """
    N = A.size(0)
    M = B.size(0)
    A_flat = A.view(N, -1)
    B_flat = B.view(M, -1)
    A_norm = torch.linalg.norm(A_flat, dim=1, keepdim=True).clamp(min=1e-12)
    B_norm = torch.linalg.norm(B_flat, dim=1, keepdim=True).clamp(min=1e-12)
    A_n = A_flat / A_norm
    B_n = B_flat / B_norm
    return A_n @ B_n.t()


def procrustes_distance(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Pairwise orthogonal Procrustes distance.

    A: (N, 27, 27), B: (M, 27, 27)
    Returns D (N, M) with d_ij = min_R ||A_i - B_j R||_F.
    We compute via SVD of (B_j^T A_i): d^2 = ||A_i||_F^2 + ||B_j||_F^2 - 2 * sum(S)
    where S are singular values of B_j^T A_i.
    """
    N, M = A.size(0), B.size(0)
    # Precompute norms
    A_norm2 = (A * A).view(N, -1).sum(dim=1)
    B_norm2 = (B * B).view(M, -1).sum(dim=1)
    D = A.new_zeros((N, M))
    for i in range(N):
        Ai = A[i]
        for j in range(M):
            Bj = B[j]
            C = Bj.t() @ Ai  # (27,27)
            # SVD
            S = torch.linalg.svdvals(C)
            # d^2 = ||A||_F^2 + ||B||_F^2 - 2 * sum(S)
            d2 = A_norm2[i] + B_norm2[j] - 2.0 * S.sum()
            D[i, j] = torch.clamp(d2, min=0.0).sqrt()
    return D


def pairwise_similarity(A: torch.Tensor, B: torch.Tensor, metric: str = "fro_cos") -> torch.Tensor:
    """Return (N, M) similarity matrix between batches of matrices.

    metric in {"fro_cos", "procrustes", "flat_cos"}.
    - fro_cos: Frobenius cosine (recommended)
    - procrustes: uses -ProcrustesDistance as similarity
    - flat_cos: cosine on flattened 729-d vectors (baseline)
    """
    if metric == "fro_cos":
        return matrix_frobenius_cosine(A, B)
    elif metric == "procrustes":
        D = procrustes_distance(A, B)
        return -D  # turn distance into similarity for InfoNCE
    elif metric == "flat_cos":
        A_flat = A.view(A.size(0), -1)
        B_flat = B.view(B.size(0), -1)
        A_flat = nn.functional.normalize(A_flat, dim=1)
        B_flat = nn.functional.normalize(B_flat, dim=1)
        return A_flat @ B_flat.t()
    else:
        raise ValueError(f"Unknown metric: {metric}")


class NTXentMatrices(nn.Module):
    """NT-Xent for batches of **matrices** with custom similarity metric.

    Positive pairs are (i, i+B) and (i+B, i) as usual.
    """

    def __init__(self, temperature: float = 0.07, metric: str = "fro_cos") -> None:
        super().__init__()
        self.temperature = temperature
        self.metric = metric

    def forward(self, A1: torch.Tensor, A2: torch.Tensor) -> torch.Tensor:
        # A1, A2: (B, 27, 27)
        Bsz = A1.size(0)
        # Build 2B x 2B similarity matrix in blocks
        # S11 and S22 are not used for positives but are computed for masking consistency
        S12 = pairwise_similarity(A1, A2, metric=self.metric)
        S21 = S12.t()
        S11 = pairwise_similarity(A1, A1, metric=self.metric)
        S22 = pairwise_similarity(A2, A2, metric=self.metric)
        top = torch.cat([S11, S12], dim=1)
        bot = torch.cat([S21, S22], dim=1)
        S = torch.cat([top, bot], dim=0)  # (2B, 2B)

        # Mask self-similarities
        mask = torch.eye(2 * Bsz, dtype=torch.bool, device=S.device)
        S = S.masked_fill(mask, -9e15)
        S = S / self.temperature

        targets = torch.arange(Bsz, device=S.device)
        loss_i = nn.functional.cross_entropy(S[:Bsz, Bsz:], targets)
        loss_j = nn.functional.cross_entropy(S[Bsz:, :Bsz], targets)
        return (loss_i + loss_j) / 2


# ------------------------------
# Training / Eval
# ------------------------------

def train(
    model: BertMatrixEncoder,
    tokenizer: AutoTokenizer,
    dataloader: DataLoader,
    device: str = "mps" if torch.backends.mps.is_available() else "cpu",
    epochs: int = 1,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    temperature: float = 0.07,
    grad_accum: int = 1,
    output_dir: str = "runs/matrix_27x27",
    matrix_metric: str = "fro_cos",
    symmetrize: bool = False,
    unit_fro_norm: bool = True,
) -> None:
    """Train loop.

    Parameters
    ----------
    model : BertMatrixEncoder
        The encoder + projection.
    tokenizer : AutoTokenizer
        Tokenizer used for special tokens.
    dataloader : DataLoader
        Batches of tokenized inputs (two views each).
    device : str, optional
        Device string, by default mps if available.
    epochs : int, optional
        Number of epochs, by default 1.
    lr : float, optional
        Learning rate, by default 2e-5.
    weight_decay : float, optional
        Weight decay, by default 0.01.
    temperature : float, optional
        NTXent temperature, by default 0.07.
    grad_accum : int, optional
        Gradient accumulation steps, by default 1.
    output_dir : str, optional
        Where to save checkpoints.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = NTXentMatrices(temperature, metric=matrix_metric)

    global_step = 0
    model.train()
    for epoch in range(epochs):
        for step, batch in enumerate(dataloader):
            view1 = {k: v.to(device) for k, v in batch["view1"].items()}
            view2 = {k: v.to(device) for k, v in batch["view2"].items()}

            M1, _ = model(**view1)  # (B, 27, 27)
            M2, _ = model(**view2)  # (B, 27, 27)

            # Optional structure constraints
            if symmetrize:
                M1 = 0.5 * (M1 + M1.transpose(-1, -2))
                M2 = 0.5 * (M2 + M2.transpose(-1, -2))
            if unit_fro_norm:
                M1 = M1 / (torch.linalg.norm(M1.view(M1.size(0), -1), dim=1).view(-1, 1, 1) + 1e-12)
                M2 = M2 / (torch.linalg.norm(M2.view(M2.size(0), -1), dim=1).view(-1, 1, 1) + 1e-12)

            loss = loss_fn(M1, M2) / grad_accum
            loss.backward()

            if (step + 1) % grad_accum == 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            if (step + 1) % 50 == 0:
                print(f"Epoch {epoch+1} Step {step+1} | Loss: {loss.item() * grad_accum:.4f}")

        # Save checkpoint each epoch
        ckpt = os.path.join(output_dir, f"epoch_{epoch+1}.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "tokenizer": tokenizer.name_or_path,
            "config": model.config.to_dict(),
        }, ckpt)
        print(f"Saved checkpoint to {ckpt}")


@torch.no_grad()
def export_embeddings(
    texts: List[str],
    model: BertMatrixEncoder,
    tokenizer: AutoTokenizer,
    device: str = "mps" if torch.backends.mps.is_available() else "cpu",
    max_length: int = 128,
) -> np.ndarray:
    """Compute matrix embeddings for a list of texts.

    Parameters
    ----------
    texts : list of str
        Input texts.
    model : BertMatrixEncoder
        Trained model.
    tokenizer : AutoTokenizer
        Tokenizer used at train time.
    device : str, optional
        Device string, by default auto.
    max_length : int, optional
        Max token length, by default 128.

    Returns
    -------
    np.ndarray
        Array of shape (N, 27, 27)
    """
    model.eval().to(device)
    embs = []
    for i in range(0, len(texts), 64):
        batch = texts[i:i+64]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        M, _ = model(**enc)  # (B, 27, 27)
        embs.append(M.cpu().numpy())
    return np.concatenate(embs, axis=0)


# ------------------------------
# Main
# ------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=str, required=True, help="Path to corpus (one text per line)")
    p.add_argument("--model_name", type=str, default="bert-base-uncased")
    p.add_argument("--output_dir", type=str, default="runs/matrix_27x27")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--matrix_metric", type=str, default="fro_cos", choices=["fro_cos", "procrustes", "flat_cos"]) 
    p.add_argument("--symmetrize", action="store_true") 
    p.add_argument("--no_unit_fro_norm", action="store_true")
    p.add_argument("--freeze_bert", action="store_true")
    p.add_argument("--use_cls", action="store_true", help="Use CLS (default False = mean pooling)")
    p.add_argument("--mlm_prob", type=float, default=0.12)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--export_embeddings", type=str, default=None, help="Path to texts to export (one per line)")
    p.add_argument("--export_path", type=str, default=None, help=".npy path to save exported matrices")
    return p.parse_args()

def main() -> None:
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    dataset = CorpusDataset(args.corpus)
    collate = Collator(tokenizer=tokenizer, max_length=args.max_length, mlm_prob=args.mlm_prob)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate)

    model = BertMatrixEncoder(
        model_name=args.model_name,
        freeze_bert=args.freeze_bert,
        use_cls=args.use_cls,
    )

    train(
        model=model,
        tokenizer=tokenizer,
        dataloader=dataloader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        grad_accum=args.grad_accum,
        output_dir=args.output_dir,
        matrix_metric=args.matrix_metric,
        symmetrize=args.symmetrize,
        unit_fro_norm=not args.no_unit_fro_norm,
    )

    if str_present(args.export_embeddings) and os.path.exists(args.export_embeddings) and str_present(args.export_path):
        with open(args.export_embeddings, "r", encoding="utf-8") as f:
            texts = [ln.strip() for ln in f if len(ln.strip()) > 0]
        mats = export_embeddings(texts, model, tokenizer, max_length=args.max_length)
        os.makedirs(os.path.dirname(args.export_path), exist_ok=True)
        np.save(args.export_path, mats)
        print(f"Saved embeddings to {args.export_path} with shape {mats.shape}")


if __name__ == "__main__":
    main()
