from __future__ import annotations

import pytest

from app.vectorstore import sparse
from app.vectorstore.sparse import encode_document, encode_query, term_index, tokenize


def weight(vector: sparse.SparseVector, term: str) -> float:
    return dict(zip(vector.indices, vector.values, strict=True)).get(term_index(term), 0.0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("getUserById", ["getuserbyid", "get", "user", "id"]),  # "by" is a stopword
        ("get_user_by_id", ["get_user_by_id", "get", "user", "id"]),
        ("HTTPServer", ["httpserver", "http", "server"]),
        ("XMLHttpRequest2", ["xmlhttprequest2", "xml", "http", "request"]),
        ("__init__", ["__init__", "init"]),
        ("user", ["user"]),
        ("src/auth/service.py", ["src", "auth", "service", "py"]),
        ("kebab-case-name", ["kebab", "case", "name"]),
    ],
)
def test_tokenize_keeps_identifiers_whole_and_split(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


def test_tokenize_drops_stopwords_question_words_and_single_characters() -> None:
    assert tokenize("Where is the get_user function? x = a + b") == ["get_user", "get", "user", "function"]


def test_tokenize_does_not_stem() -> None:
    assert tokenize("users user") == ["users", "user"]


def test_term_index_is_stable_32_bit() -> None:
    # Pinned: changing the hash changes every stored vector, which requires a new SPARSE_ENCODER.
    assert term_index("user") == 460653212
    assert term_index("get_user") == 3055258463
    assert all(0 <= term_index(t) < 2**32 for t in ("a" * 50, "ü", "x1"))


def test_document_weights_saturate_with_term_frequency() -> None:
    once = weight(encode_document("token " + "filler " * 20), "token")
    twice = weight(encode_document("token token " + "filler " * 19), "token")
    many = weight(encode_document("token " * 21), "token")
    assert 0 < once < twice < many < 2.2  # bounded by k1 + 1


def test_document_weights_are_normalized_by_length() -> None:
    short = weight(encode_document("token " + "filler " * 10), "token")
    long = weight(encode_document("token " + "filler " * 1000), "token")
    assert long < short


def test_extra_terms_are_counted() -> None:
    vector = encode_document("return value", extra_terms=["login", "login"])
    assert weight(vector, "login") > weight(vector, "return") > 0


def test_vectors_are_sorted_and_unique() -> None:
    vector = encode_document("b a c b a get_user getUser")
    assert vector.indices == sorted(set(vector.indices))
    assert len(vector.values) == len(vector.indices)


def test_query_weighs_each_distinct_term_once() -> None:
    vector = encode_query("get_user get_user user")
    assert set(vector.values) == {1.0}
    assert len(vector.indices) == len({term_index(t) for t in ("get_user", "get", "user")})


def test_empty_text_gives_an_empty_vector() -> None:
    assert encode_document("").indices == []
    assert encode_query("the is ?").indices == []


def test_hash_collisions_add_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sparse, "term_index", lambda term: 7)
    separate = encode_document("alpha beta")
    assert separate.indices == [7]
    assert len(separate.values) == 1
    alone = encode_document("alpha")
    assert separate.values[0] > alone.values[0]
