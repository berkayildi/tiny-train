"""Tokenise FineWeb-Edu into uint16 shards with the GPT-2 tokeniser."""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset

ENC = tiktoken.get_encoding("gpt2")
EOT = ENC.eot_token


def encode(text: str) -> np.ndarray:
    return np.array(ENC.encode_ordinary(text) + [EOT], dtype=np.uint16)


def save(tokens: np.ndarray, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tokens.tofile(tmp)
    tmp.rename(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/fineweb")
    p.add_argument("--tokens", type=int, default=500_000_000)
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("shard_*"):
        old.unlink()
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
    )
    buf = np.empty(args.shard_tokens, dtype=np.uint16)
    fill, shard, total = 0, 0, 0
    with Pool(args.workers) as pool:
        for toks in pool.imap(encode, (row["text"] for row in ds), chunksize=64):
            while len(toks):
                take = min(len(toks), args.shard_tokens - fill)
                buf[fill : fill + take] = toks[:take]
                fill, toks = fill + take, toks[take:]
                if fill == args.shard_tokens:
                    save(buf, out / f"shard_{shard:03d}.bin")
                    print(f"wrote shard {shard}", flush=True)
                    shard, fill, total = shard + 1, 0, total + args.shard_tokens
            if total >= args.tokens:
                break
    if fill and total < args.tokens:
        save(buf[:fill], out / f"shard_{shard:03d}.bin")
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
