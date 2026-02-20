from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from ..tokenization_utils_base import PreTrainedTokenizerBase


def compute_tokenization_stats(tokenizer: "PreTrainedTokenizerBase", texts: list[str]) -> dict:
    """Compute tokenization statistics over a list of texts.

    Returns a dict with ``total_tokens``, ``avg_tokens_per_text``, ``max_tokens``,
    ``min_tokens``, ``unk_token_count``, and ``compression_ratio``.
    """
    if not texts:
        return {
            "total_tokens": 0,
            "avg_tokens_per_text": 0,
            "max_tokens": 0,
            "min_tokens": 0,
            "unk_token_count": 0,
            "compression_ratio": 0.0,
        }

    unk_id = getattr(tokenizer, "unk_token_id", None)
    total_tokens = 0
    total_chars = 0
    unk_count = 0
    lengths: list[int] = []

    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        lengths.append(len(ids))
        total_tokens += len(ids)
        total_chars += len(text)
        if unk_id is not None:
            unk_count += ids.count(unk_id)

    return {
        "total_tokens": total_tokens,
        "avg_tokens_per_text": total_tokens / len(texts),
        "max_tokens": max(lengths),
        "min_tokens": min(lengths),
        "unk_token_count": unk_count,
        "compression_ratio": total_chars / total_tokens if total_tokens else 0.0,
    }
