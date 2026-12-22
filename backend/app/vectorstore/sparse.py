"""Code-aware BM25 sparse vectors.

Documents carry BM25 term weights: term frequency with saturation (k1) and length
normalization (b). Qdrant's IDF modifier multiplies in the inverse document frequency at
query time, computed over the whole collection. A query weighs each distinct term 1.

Tokens keep identifiers whole and also split them, so ``get_user_by_id``,
``getUserById`` and "get user by id" share terms, while the exact identifier, a rarer
term, scores highest. Nothing is stemmed: ``users`` and ``user`` differ, as they do in code.

Changing tokenization or weights changes stored vectors, so it changes ``SPARSE_ENCODER``,
which is recorded in each collection's metadata and checked before use.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

SPARSE_ENCODER = "bm25-code-v1"

_K1 = 1.2
_B = 0.75
# Length normalization pivot, in these tokens: about the median chunk.
_AVERAGE_DOCUMENT_TOKENS = 250

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_SUBWORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "if", "in", "into",
    "is", "it", "its", "of", "on", "or", "that", "the", "their", "then", "there", "these", "this",
    "to", "was", "were", "which", "will", "with",
    # Question words, which fill queries but say nothing about code.
    "what", "where", "when", "who", "why", "how", "does", "do", "did", "can", "could", "should",
    "would", "me", "my", "we", "our", "you", "your",
})


@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: list[int]
    values: list[float]


def tokenize(text: str) -> list[str]:
    """Lowercased terms: each identifier, then its snake_case and camelCase parts."""
    terms: list[str] = []
    for match in _WORD_RE.finditer(text):
        word = match.group()
        whole = word.lower()
        if len(whole) > 1 and whole not in _STOPWORDS:
            terms.append(whole)
        parts = [part.lower() for piece in word.split("_") for part in _SUBWORD_RE.findall(piece)]
        if parts != [whole]:  # also strips underscores: __init__ -> init
            terms.extend(p for p in parts if len(p) > 1 and p not in _STOPWORDS)
    return terms


@lru_cache(maxsize=200_000)
def term_index(term: str) -> int:
    """Stable 32-bit index for a term (Qdrant sparse indices are uint32)."""
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "little")


def encode_document(text: str, extra_terms: Iterable[str] = ()) -> SparseVector:
    """BM25 document weights for ``text`` plus ``extra_terms`` (path and symbol terms)."""
    counts = Counter(tokenize(text))
    counts.update(extra_terms)
    length = sum(counts.values())
    norm = _K1 * (1 - _B + _B * length / _AVERAGE_DOCUMENT_TOKENS)
    weights: dict[int, float] = {}
    for term, frequency in counts.items():
        index = term_index(term)
        weights[index] = weights.get(index, 0.0) + frequency * (_K1 + 1) / (frequency + norm)
    return _sorted(weights)


def encode_query(text: str) -> SparseVector:
    return _sorted(dict.fromkeys((term_index(term) for term in tokenize(text)), 1.0))


def _sorted(weights: dict[int, float]) -> SparseVector:
    indices = sorted(weights)
    return SparseVector(indices=indices, values=[weights[i] for i in indices])
