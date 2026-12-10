"""Vietnamese lexical normalization shared by the BM25 index and query builder."""

import re
import unicodedata
from collections.abc import Callable

# Bump when tokenization or normalization changes: it names the derived BM25 index.
LEXICAL_VERSION = 6
_WORD = re.compile(r"\w+")
_TONES = "\u0300\u0301\u0303\u0309\u0323"
_COMBINING = "\u0300-\u036f"
# In NFD text: a tone on the first vowel of a word-final oa/oe/uy pair moves to the second.
_MISPLACED = re.compile(
    rf"(o)([{_TONES}])([ae])(?![\w{_COMBINING}])|(u)([{_TONES}])(y)(?![\w{_COMBINING}])"
)


def _move_tone(match: re.Match) -> str:
    first, tone, last = (group for group in match.groups() if group is not None)
    return first + last + tone


def canonical(text: str) -> str:
    """NFC, casefold and canonical tone placement for oa/oe/uy endings."""
    decomposed = unicodedata.normalize(
        "NFD", unicodedata.normalize("NFC", text).casefold()
    )
    return unicodedata.normalize("NFC", _MISPLACED.sub(_move_tone, decomposed))


def accented_tokens(text: str) -> list[str]:
    return _WORD.findall(canonical(text))


def folded_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold()).replace("đ", "d")
    return _WORD.findall("".join(c for c in normalized if not unicodedata.combining(c)))


def is_accented(query: str) -> bool:
    return accented_tokens(query) != folded_tokens(query)


def query_tokenizer(query: str) -> Callable[[str], list[str]]:
    """Tokenizer of the BM25 column this query searches: accented or folded."""
    return accented_tokens if is_accented(query) else folded_tokens


def fts_expression(query: str, keyword: bool) -> str:
    """FTS5 MATCH expression over the accented or folded column."""
    accented = is_accented(query)
    tokenize = accented_tokens if accented else folded_tokens
    column = "accented" if accented else "folded"

    def phrase(words: list[str]) -> str:
        return f'{column} : "{" ".join(words)}"'

    terms = tokenize(query)
    if not terms:
        return ""
    if not keyword:
        bigrams = [[a, b] for a, b in zip(terms, terms[1:])]
        clauses = [phrase(b) for b in bigrams] + [phrase([t]) for t in terms]
        return " OR ".join(dict.fromkeys(clauses))
    if query.count('"') % 2:
        raise ValueError("Close the double quote around the search phrase.")
    clauses = []
    for quoted, word in re.findall(r'"([^"]*)"|([^\s"]+)', query):
        words = tokenize(quoted or word)
        if words:
            if quoted:
                clauses.append(phrase(words))
            else:
                clauses.extend(phrase([w]) for w in words)
    return " AND ".join(dict.fromkeys(clauses))
