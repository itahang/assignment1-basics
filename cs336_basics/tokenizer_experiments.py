import random
import os
from tokenizer import Tokenizer
from pathlib import Path


def sample_documents(path, n=10, delim="<|endoftext|>", seed=0):
    rng = random.Random(seed)
    delim_b = delim.encode("utf-8")
    size = os.path.getsize(path)
    docs = []
    with open(path, "rb") as f:
        while len(docs) < n:
            f.seek(rng.randrange(size))
            buf = b""

            while buf.count(delim_b) < 2:
                chunk = f.read(1 << 16)
                if not chunk:
                    break
                buf += chunk
            parts = buf.split(delim_b)
            if len(parts) >= 3:
                doc = parts[1].decode("utf-8", errors="ignore").strip()
                if doc:
                    docs.append(doc)
    return docs


def question1():
    
    print("For OWT")
    
    path_gpt = Path("data") / "owt_train.txt"
    docs = sample_documents(str(path_gpt))
    owt_vocab = Path("tokenized") / "vocab_owt_train.pkl"
    owt_merge = Path("tokenized") / "merges_owt_train.pkl"
    tkn: Tokenizer = Tokenizer.from_files(
        Tokenizer,
        owt_vocab,
        owt_merge,
        "<|endoftext|>",
    )

    total_bytes = 0
    total_tokens = 0
    for d in docs:
        total_bytes += len(d.encode("utf-8"))
        total_tokens += len(tkn.encode(d))

    print("Original size (bytes):      ", total_bytes)
    print("Number of tokens:           ", total_tokens)
    print("Compression ratio:          ", total_bytes / total_tokens, "bytes/token")
    print("Encoded size as u32 (bytes):", total_tokens * 4)
    print("Encoded size as u16 (bytes):", total_tokens * 2)


def main():
    question1()


if __name__ == "__main__":
    main()
