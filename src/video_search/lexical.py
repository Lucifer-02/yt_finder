"""Vietnamese lexical normalization shared by the BM25 index and query builder."""

import re
import unicodedata

_WORD = re.compile(r"\w+")
_TONES = "̣̀́̉̃"
# Tone on the first vowel of a closing oa/oe/uy pair: move it to the second vowel.
_MISPLACED = re.compile(rf"^(.*[ou])([{_TONES}])([aey])$", re.DOTALL)
_PAIRS = {"o": "ae", "u": "y"}


def _fix_syllable(match: re.Match) -> str:
    token = unicodedata.normalize("NFD", match.group())
    found = _MISPLACED.match(token)
    if found:
        head, tone, last = found.groups()
        # head ends with the plain first vowel; the pair must be oa/oe/uy.
        if last in _PAIRS.get(head[-1], ""):
            token = head + last + tone
    return unicodedata.normalize("NFC", token)


def canonical(text: str) -> str:
    """NFC, casefold and canonical tone placement for oa/oe/uy endings."""
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())
    return unicodedata.normalize("NFC", _WORD.sub(_fix_syllable, text))


def accented_tokens(text: str) -> list[str]:
    return _WORD.findall(canonical(text))


def folded_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold()).replace("đ", "d")
    return _WORD.findall("".join(c for c in normalized if not unicodedata.combining(c)))


def is_accented(query: str) -> bool:
    return accented_tokens(query) != folded_tokens(query)


def fts_expression(query: str, keyword: bool) -> str:
    """FTS5 MATCH expression over the accented or folded column."""
    accented = is_accented(query)
    column = "accented" if accented else "folded"
    tokenize = accented_tokens if accented else folded_tokens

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
