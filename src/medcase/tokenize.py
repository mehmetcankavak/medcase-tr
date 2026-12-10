"""Tokenizer and sentence splitter shared by annotation export and models.

Keeps dates, times and numbers whole ("12.03.2025", "23:40'ta", "2.840") and keeps
Turkish suffixes after an apostrophe on the word ("BT'de").
"""
import re

TOKEN_RE = re.compile(r"\d+(?:[.,:/]\d+)*(?:['’]\w+)?|\w+(?:[-'’]\w+)*|[^\w\s]")
ABBREVIATIONS = {"Dr", "Op", "Uzm", "Prof", "Doç", "No", "vb", "örn"}


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """(token, start, end) with character offsets into `text`."""
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def split_sentences(text: str, tokens: list[tuple[str, int, int]]) -> list[list[int]]:
    """Group token indices into sentences: break at line ends and at . ? ! (not after abbreviations)."""
    sents, cur = [], []
    for i, (tok, start, _) in enumerate(tokens):
        if cur and "\n" in text[tokens[cur[-1]][2]:start]:
            sents.append(cur)
            cur = []
        cur.append(i)
        if tok in {".", "?", "!"} and not (i > 0 and tokens[i - 1][0] in ABBREVIATIONS):
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    return sents
