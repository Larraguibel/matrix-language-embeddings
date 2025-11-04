#!/usr/bin/env python3
import os
import sys
import argparse
import gzip
import bz2
import lzma
import shutil
import time
import re
from pathlib import Path

# ---------------------------
# Utilities
# ---------------------------

def normalize_whitespace(s: str) -> str:
    # Compacta espacios y líneas; útil para "un texto por línea"
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def ensure_parent_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

def human(n):
    for unit in ["B","KB","MB","GB","TB"]:
        if n < 1024.0:
            return f"{n:3.1f}{unit}"
        n /= 1024.0

# ---------------------------
# Option A: enwik9 (≈1 GB)
# ---------------------------

def guess_opener(path: Path):
    # Devuelve el "open" correcto según extensión
    if path.suffix in [".gz"]:
        return gzip.open
    if path.suffix in [".bz2"]:
        return bz2.open
    if path.suffix in [".xz", ".lzma"]:
        return lzma.open
    return open

def download_enwik9(dest_file: Path):
    """
    Descarga enwik9 (~1 GB). Es un subset clásico de Wikipedia.
    Queda tal cual; si viene comprimido y quieres texto plano, descomprime luego.
    """
    import requests

    # URL clásica; si cae, cambia por un mirror conocido de "Large Text Compression Benchmark"
    url = "http://mattmahoney.net/dc/enwik9.zip"  # ~1GB ZIP
    ensure_parent_dir(dest_file)
    tmp = dest_file.with_suffix(dest_file.suffix + ".part")

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        written = 0
        t0 = time.time()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
                    if written % (50 * 1024 * 1024) < 1024 * 1024:
                        dt = time.time() - t0
                        rate = written / max(dt, 1e-6)
                        print(f"\r{human(written)}/{human(total)} @ {human(rate)}/s", end="")
        print()
    tmp.rename(dest_file)
    print(f"✓ enwik9 descargado en: {dest_file}")

# ---------------------------
# Option B: Hugging Face Datasets (streaming + size cap)
# ---------------------------

def build_hf_corpus(
    dataset_name: str,
    config: str,
    split: str,
    text_field: str,
    out_path: Path,
    target_size_gb: float,
    hf_token: str | None = None,
    min_chars: int = 1,
):
    """
    Descarga en streaming un dataset de HF y lo vuelca a texto plano
    (un documento por línea), hasta alcanzar ~target_size_gb.
    """
    from datasets import load_dataset

    ensure_parent_dir(out_path)
    bytes_target = int(target_size_gb * (1024**3))
    bytes_written = 0
    count = 0

    print(f"→ Cargando dataset: {dataset_name} / {config} / {split} (streaming=True)")
    ds = load_dataset(dataset_name, config, split=split, streaming=True, token=hf_token)

    with open(out_path, "w", encoding="utf-8") as f:
        for ex in ds:
            txt = ex.get(text_field, "")
            if not isinstance(txt, str):
                continue
            txt = normalize_whitespace(txt)
            if len(txt) < min_chars:
                continue
            # Graba "un texto por línea"
            f.write(txt + "\n")
            bytes_written += len(txt.encode("utf-8")) + 1
            count += 1
            if count % 10_000 == 0:
                print(f"\r{count} docs, {human(bytes_written)} escritos...", end="")
            if bytes_written >= bytes_target:
                break

    print(f"\n✓ Escribí {human(bytes_written)} en {out_path} ({count} docs).")

# ---------------------------
# CLI
# ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Descarga corpus (enwik9 o HF Datasets) a texto plano.")
    sub = p.add_subparsers(dest="mode", required=True)

    # enwik9
    p_enwik9 = sub.add_parser("enwik9", help="Descargar enwik9 (~1GB)")
    p_enwik9.add_argument("--out", type=str, required=True, help="Ruta del archivo de salida, p.ej. data/enwik9.zip")

    # HF
    p_hf = sub.add_parser("hf", help="Descargar dataset de Hugging Face (streaming, tope por tamaño)")
    p_hf.add_argument("--dataset", type=str, required=True, help='Nombre del dataset (p.ej. "wikipedia")')
    p_hf.add_argument("--config", type=str, required=True, help='Config del dataset (p.ej. "20220301.en" o "en")')
    p_hf.add_argument("--split", type=str, default="train", help='Split (p.ej. "train")')
    p_hf.add_argument("--text_field", type=str, default="text", help='Campo que contiene el texto (default: "text")')
    p_hf.add_argument("--out", type=str, required=True, help="Archivo .txt destino (un texto por línea)")
    p_hf.add_argument("--gb", type=float, default=2.0, help="Tamaño objetivo en GB (default: 2.0)")
    p_hf.add_argument("--min_chars", type=int, default=1, help="Mínimo de caracteres por doc (default: 1)")

    return p.parse_args()

def main():
    args = parse_args()
    if args.mode == "enwik9":
        download_enwik9(Path(args.out))
    elif args.mode == "hf":
        hf_token = os.getenv("HF_TOKEN", None)
        build_hf_corpus(
            dataset_name=args.dataset,
            config=args.config,
            split=args.split,
            text_field=args.text_field,
            out_path=Path(args.out),
            target_size_gb=args.gb,
            hf_token=hf_token,
            min_chars=args.min_chars,
        )
    else:
        raise SystemExit("Unknown mode")

if __name__ == "__main__":
    main()
