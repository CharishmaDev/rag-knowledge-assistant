from typing import Protocol


class Tokenizer(Protocol):
    def num_special_tokens_to_add(self, pair: bool = False) -> int: ...
    def __call__(self, text: str, **kwargs): ...


def chunk_text(text: str, tokenizer: Tokenizer, limit: int, size: int, overlap: int):
    budget = min(size, limit - tokenizer.num_special_tokens_to_add(pair=False))
    if budget < 1 or not 0 <= overlap < budget:
        raise ValueError(f"Overlap must be smaller than the effective chunk size ({budget} tokens).")
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)["offset_mapping"]
    start = 0
    while start < len(offsets):
        end = min(start + budget, len(offsets))
        while end > start:
            candidate = text[offsets[start][0]:offsets[end - 1][1]].strip()
            # A standalone substring can tokenize differently at a word boundary.
            count = len(tokenizer(candidate, truncation=False, verbose=False)["input_ids"])
            if candidate and count <= limit:
                yield candidate
                break
            end -= 1
        if end <= start:
            raise ValueError("The tokenizer could not fit a text span within the model limit.")
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)
