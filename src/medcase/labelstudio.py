"""Convert between MedCase-TR documents and Label Studio JSON."""
import csv
import json
import warnings
from pathlib import Path

from .conll import Document, Sentence
from .labels import ENTITY_TYPES
from .tokenize import split_sentences, tokenize


def build_import(synthetic_dir: str | Path) -> list[dict]:
    """Label Studio tasks from data/synthetic/cases.csv."""
    root = Path(synthetic_dir)
    tasks = []
    with open(root / "cases.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            text = (root / row["file"]).read_text(encoding="utf-8")
            tasks.append({"data": {"text": text, "doc_id": row["doc_id"],
                                   "case_id": row["case_id"], "doc_type": row["doc_type"]}})
    return tasks


def spans_to_document(text: str, spans: list[tuple[int, int, str]], doc_id: str, case_id: str) -> Document:
    """Character spans -> BIO-tagged sentences. A token takes the label of the span it overlaps.

    Overlapping spans follow guideline rule 1: the longer span wins, the shorter one is dropped
    with a warning so the annotator can clean it up.
    """
    toks = tokenize(text)
    tags = ["O"] * len(toks)
    for s_start, s_end, label in sorted(spans, key=lambda x: (-(x[1] - x[0]), x[0])):
        if label not in ENTITY_TYPES:
            raise ValueError(f"{doc_id}: unknown label {label!r}")
        inside = [i for i, (_, a, b) in enumerate(toks) if a < s_end and b > s_start]
        if any(tags[i] != "O" for i in inside):
            warnings.warn(f"{doc_id}: dropped {text[s_start:s_end]!r} ({label}), overlaps a longer entity")
            continue
        for k, i in enumerate(inside):
            tags[i] = ("B-" if k == 0 else "I-") + label
    doc = Document(doc_id=doc_id, case_id=case_id)
    for idx in split_sentences(text, toks):
        doc.sentences.append(Sentence([toks[i][0] for i in idx], [tags[i] for i in idx]))
    return doc


def export_to_documents(export_json: str | Path) -> dict[str, list[Document]]:
    """Label Studio JSON export -> {annotator id: documents}. Skipped/cancelled annotations are ignored."""
    tasks = json.loads(Path(export_json).read_text(encoding="utf-8"))
    by_annotator: dict[str, list[Document]] = {}
    for task in tasks:
        data = task["data"]
        for ann in task.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            spans = [(r["value"]["start"], r["value"]["end"], r["value"]["labels"][0])
                     for r in ann.get("result", []) if r.get("type") == "labels"]
            who = str(ann.get("completed_by", "unknown"))
            by_annotator.setdefault(who, []).append(
                spans_to_document(data["text"], spans, data["doc_id"], data["case_id"]))
    return by_annotator
