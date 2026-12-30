import pickle
from collections.abc import Iterable, Iterator

import regex as re


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = dict(vocab)
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

        self.token_to_id = {tok: i for i, tok in self.vocab.items()}

        for sp in self.special_tokens:
            b = sp.encode("utf-8")
            if b not in self.token_to_id:
                new_id = max(self.vocab) + 1
                self.vocab[new_id] = b
                self.token_to_id[b] = new_id

        self.merge_rank = {mer: i for i, mer in enumerate(self.merges)}

        if self.special_tokens:
            alts = sorted(self.special_tokens, key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in alts) + ")")
            self._special_set = set(self.special_tokens)
        else:
            self._special_re = None
            self._special_set = set()

    def pre_tokenization(self, text: str):
        return [t.group().encode("utf-8") for t in self.PAT.finditer(text)]

    def tokenize(self, pre_token: bytes) -> list[int]:
        parts = [bytes([b]) for b in pre_token]

        while len(parts) > 1:
            best_rank, best_i = None, None
            for i in range(len(parts) - 1):
                r = self.merge_rank.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_i is None:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]

        return [self.token_to_id[p] for p in parts]

    def encode(self, text: str) -> list[int]:
        pieces = self._special_re.split(text) if self._special_re else [text]
        ids = []
        for piece in pieces:
            if not piece:
                continue
            if piece in self._special_set:
                ids.append(self.token_to_id[piece.encode("utf-8")])
            else:
                for pt in self.pre_tokenization(piece):
                    ids.extend(self.tokenize(pt))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    @staticmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):  # type: ignore
        with open(merges_filepath, "rb") as f:
            m = pickle.load(f)
        with open(vocab_filepath, "rb") as f:
            v = pickle.load(f)
        return cls(v, m, special_tokens)
