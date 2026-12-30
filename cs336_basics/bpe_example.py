import os


def create_token_count(tokens: list[tuple[bytes, ...]]) -> dict[tuple[bytes, ...], int]:
    pre_token_counts: dict[tuple[bytes, ...], int] = {}
    for tok in tokens:
        if tok not in pre_token_counts:
            pre_token_counts[tok] = 1
        else:
            pre_token_counts[tok] += 1
    return pre_token_counts


def pairs(pairs_count, txt, count):
    for f, s in zip(txt, txt[1:]):
        pair = (f, s)
        pairs_count[pair] = pairs_count.get(pair, 0) + count


def populate_pc(pair_count: dict[tuple[bytes, ...], int], token_counts: dict[tuple[bytes, ...], int]):
    for token, count in token_counts.items():
        pairs(pair_count, token, count)
    return pair_count


def create_pre_tokens(text: str):
    pre_tokens = [tuple(bytes([b]) for b in token.encode("utf-8")) for token in text.split(" ")]
    return pre_tokens


def get_max_pair(pair_count: dict[tuple[bytes, ...], int]):
    return max(pair_count, key=lambda p: (pair_count[p], p))


def replace_pair(
    token: tuple[bytes, ...],
    pair: tuple[bytes, ...],
) -> tuple[bytes, ...]:
    new_token = []
    i = 0
    while i < len(token):
        if i + 1 < len(token) and (token[i], token[i + 1]) == pair:
            new_token.append(token[i] + token[i + 1])
            i += 2
        else:
            new_token.append(token[i])
            i += 1
    return tuple(new_token)


def merge(
    vocab: list[bytes],
    pre_tokens: list[tuple[bytes, ...]],
    pair: tuple[bytes, bytes],
) -> list[tuple[bytes, ...]]:
    vocab.append(pair[0] + pair[1])
    new_pre_tokens = []
    for token in pre_tokens:
        new_pre_tokens.append(replace_pair(token, pair))
    return new_pre_tokens


def learn(text: str, iterations: int):
    vocab = [bytes([b]) for b in range(256)]
    vocab.append(b"<|endoftext|>")
    merges = []
    pre_tokens = create_pre_tokens(text)
    for _ in range(iterations):
        token_counts = create_token_count(pre_tokens)
        pair_count = {}
        populate_pc(pair_count, token_counts)
        if not pair_count:
            break
        max_pair = get_max_pair(pair_count)
        merges.append(max_pair)
        pre_tokens = merge(vocab, pre_tokens, max_pair)  # type: ignore
    return vocab, merges


text = """low low low low low lower lower widest widest widest newest newest newest newest newest newest"""

if __name__ == "__main__":
    v, m = learn(text, 6)
    print("Vocab: ", v[-6:])
    print("Merges: ", m)
