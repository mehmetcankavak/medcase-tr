"""Inter-annotator agreement: token-level Cohen's kappa and entity-level F1."""

from collections import Counter

from .conll import Document


def _aligned_tags(a: list[Document], b: list[Document]) -> tuple[list[str], list[str]]:
    b_by_id = {d.doc_id: d for d in b}
    tags_a: list[str] = []
    tags_b: list[str] = []
    for doc_a in a:
        doc_b = b_by_id.get(doc_a.doc_id)
        if doc_b is None:
            continue
        toks_a = [t for s in doc_a.sentences for t in s.tokens]
        toks_b = [t for s in doc_b.sentences for t in s.tokens]
        if toks_a != toks_b:
            raise ValueError(f"document {doc_a.doc_id}: tokens differ between annotators")
        tags_a += [t for s in doc_a.sentences for t in s.tags]
        tags_b += [t for s in doc_b.sentences for t in s.tags]
    if not tags_a:
        raise ValueError("no shared documents between the two files")
    return tags_a, tags_b


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("label lists must be non-empty and of equal length")
    n = len(labels_a)
    p_o = sum(x == y for x, y in zip(labels_a, labels_b)) / n
    count_a, count_b = Counter(labels_a), Counter(labels_b)
    p_e = sum(count_a[k] * count_b[k] for k in count_a.keys() | count_b.keys()) / (n * n)
    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1 - p_e)


def entities(tags: list[str]) -> set[tuple[int, int, str]]:
    """(start, end_exclusive, type) spans from a BIO sequence."""
    spans = set()
    start, etype = None, None
    for i, tag in enumerate(tags + ["O"]):
        if tag.startswith("B-") or tag == "O" or (tag.startswith("I-") and tag[2:] != etype):
            if start is not None:
                spans.add((start, i, etype))
                start, etype = None, None
            if tag.startswith("B-") or tag.startswith("I-"):
                start, etype = i, tag[2:]
    return spans


def entity_f1(tags_a: list[str], tags_b: list[str]) -> float:
    ea, eb = entities(tags_a), entities(tags_b)
    if not ea and not eb:
        return 1.0
    match = len(ea & eb)
    return 2 * match / (len(ea) + len(eb))


def agreement_report(a: list[Document], b: list[Document]) -> dict[str, float]:
    tags_a, tags_b = _aligned_tags(a, b)
    return {
        "tokens": len(tags_a),
        "kappa": cohen_kappa(tags_a, tags_b),
        "entity_f1": entity_f1(tags_a, tags_b),
    }
