import argparse
import os
import shutil
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from bpe_tokenization import find_chunk_boundaries
from tokenizer import Tokenizer

MB = 1024 * 1024
EOT = "<|endoftext|>"
CHUNK_SIZE = 20 * MB


@dataclass(frozen=True)
class DatasetConfig:
    vocab: Path
    merges: Path
    splits: dict[str, Path]  # split name -> raw text file


DATASETS: dict[str, DatasetConfig] = {
    "OWT": DatasetConfig(
        vocab=Path("tokenized") / "vocab_owt_train.pkl",
        merges=Path("tokenized") / "merges_owt_train.pkl",
        splits={
            "train": Path("data") / "owt_train.txt",
            "valid": Path("data") / "owt_valid.txt",
        },
    ),
    "GPT": DatasetConfig(
        vocab=Path("tokenized") / "vocab_gpt_train.pkl",
        merges=Path("tokenized") / "merges_gpt_train.pkl",
        splits={
            "train": Path("data") / "TinyStoriesV2-GPT4-train.txt",
            "valid": Path("data") / "TinyStoriesV2-GPT4-valid.txt",
        },
    ),
}

tok: Tokenizer | None = None


def init_worker(vocab: Path, merges: Path, special_tokens: list[str]) -> None:
    global tok
    tok = Tokenizer.from_files(Tokenizer, vocab, merges, special_tokens)


def worker(args: tuple[Path, int, int, int, Path]) -> tuple[int, int]:
    input_path, start, end, tag, chunk_dir = args
    if tok is None:
        raise RuntimeError("tokenizer not initialized in this worker")

    with open(input_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    ids = np.asarray(tok.encode(text), dtype=np.int64)
    assert ids.size == 0 or ids.max() < 2**16, "token id does not fit in uint16"

    np.save(chunk_dir / f"{tag}.npy", ids.astype(np.uint16))
    return tag, int(ids.size)


def make_boundaries(input_path: Path) -> list[int]:
    n_chunks = max(1, os.path.getsize(input_path) // CHUNK_SIZE)
    with open(input_path, "rb") as f:
        return find_chunk_boundaries(f, n_chunks, EOT.encode("utf-8"))


def encode_chunks(
    cfg: DatasetConfig, input_path: Path, chunk_dir: Path, workers: int
) -> dict[int, int]:
    b = make_boundaries(input_path)
    num = len(b) - 1
    tasks = (
        (input_path, s, e, i, chunk_dir) for i, (s, e) in enumerate(zip(b, b[1:]))
    )

    counts: dict[int, int] = {}
    with Pool(
        workers,
        initializer=init_worker,
        initargs=(cfg.vocab, cfg.merges, [EOT]),
    ) as p:
        for done, (tag, n_tokens) in enumerate(
            p.imap_unordered(worker, tasks), start=1
        ):
            counts[tag] = n_tokens
            print(f"\rchunk {done}/{num}", end="", flush=True)
    print()
    assert sorted(counts) == list(range(num)), "some chunks are missing"
    return counts


def merge_chunks(chunk_dir: Path, counts: dict[int, int], out_path: Path) -> None:
    total = 0
    with open(out_path, "wb") as out:
        for i in range(len(counts)):
            arr = np.load(chunk_dir / f"{i}.npy")
            assert arr.dtype == np.uint16
            assert len(arr) == counts[i]
            arr.tofile(out)
            total += len(arr)
    assert os.path.getsize(out_path) == total * 2
    print(f"wrote {total:,} tokens to {out_path}")


def run(name: str, split: str, workers: int) -> None:
    cfg = DATASETS[name]
    input_path = cfg.splits[split]

    chunk_dir = Path("pre_merge") / f"{name}_{split}"
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)  # no stale chunks from earlier runs
    chunk_dir.mkdir(parents=True)

    out_path = Path("encoded") / f"{name}_{split}.bin"
    out_path.parent.mkdir(exist_ok=True)

    counts = encode_chunks(cfg, input_path, chunk_dir, workers)
    merge_chunks(chunk_dir, counts, out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("split", choices=["train", "valid"])
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    run(args.dataset, args.split, args.workers)