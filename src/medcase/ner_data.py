"""Shared data helpers for the neural NER models (BiLSTM-CRF, BERTurk).

All models in the comparison use the same case-level split, the same training subsets
for the learning curve and the same metric, so the numbers in the report are comparable.
"""
import random

from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

from .conll import Document, Sentence, read_conll
from .split import split_by_case


def load_docs(paths: list[str]) -> list[Document]:
    return [d for p in paths for d in read_conll(p)]


def sentences(docs: list[Document]) -> list[Sentence]:
    return [s for d in docs for s in d.sentences]


def make_split(docs: list[Document], split_seed: int = 42) -> dict[str, list[Document]]:
    """Case-level 70/15/15 split. The split seed is fixed; model seeds vary on top of it."""
    return split_by_case(docs, seed=split_seed)


def subsample_docs(docs: list[Document], frac: float, seed: int = 0) -> list[Document]:
    """First `frac` of the training documents in a fixed shuffled order (learning curve).

    The order does not depend on the model seed, so 25% is always a subset of 50%.
    """
    if frac >= 1.0:
        return list(docs)
    order = sorted(docs, key=lambda d: d.doc_id)
    random.Random(seed).shuffle(order)
    n = max(1, round(len(order) * frac))
    return order[:n]


def evaluate(gold: list[list[str]], pred: list[list[str]]) -> dict:
    """Entity-level (exact span + type) scores with seqeval."""
    report = classification_report(gold, pred, output_dict=True, zero_division=0)
    per_type = {k: round(v["f1-score"], 4) for k, v in report.items()
                if k not in {"micro avg", "macro avg", "weighted avg"}}
    return {
        "precision": round(precision_score(gold, pred, zero_division=0), 4),
        "recall": round(recall_score(gold, pred, zero_division=0), 4),
        "f1": round(f1_score(gold, pred, zero_division=0), 4),
        "per_type_f1": per_type,
    }


def write_predictions(sents: list[Sentence], preds: list[list[str]], path: str) -> None:
    """token<TAB>gold<TAB>pred, a blank line between sentences (for error analysis)."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s, p in zip(sents, preds):
            for tok, g, q in zip(s.tokens, s.tags, p):
                f.write(f"{tok}\t{g}\t{q}\n")
            f.write("\n")
