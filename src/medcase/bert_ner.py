"""Token classification with a pretrained Turkish BERT (BERTurk, or BioBERTurk if available).

Labels go on the first sub-word of each word; the other sub-words get -100 and are ignored
by the loss. At prediction time the first sub-word's label is taken for the whole word, and
any I-X that does not continue an entity is turned into B-X so the output is valid BIO.
"""
import torch

from .labels import BIO_TAGS, ID2TAG, TAG2ID


def encode(sents, tokenizer, max_len: int = 256) -> list[dict]:
    """sents: list of (tokens, tags). Returns one feature dict per sentence."""
    feats = []
    for toks, tags in sents:
        enc = tokenizer(toks, is_split_into_words=True, truncation=True, max_length=max_len)
        word_ids = enc.word_ids()
        labels, prev = [], None
        for w in word_ids:
            if w is None or w == prev:
                labels.append(-100)
            else:
                labels.append(TAG2ID[tags[w]] if tags else 0)
            prev = w
        feats.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                      "labels": labels, "word_ids": word_ids, "n_words": len(toks)})
    return feats


def collate(batch, pad_id: int):
    n = max(len(f["input_ids"]) for f in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    for i, f in enumerate(batch):
        k = len(f["input_ids"])
        ids[i, :k] = torch.tensor(f["input_ids"])
        att[i, :k] = torch.tensor(f["attention_mask"])
        lab[i, :k] = torch.tensor(f["labels"])
    return ids, att, lab


def repair_bio(tags: list[str]) -> list[str]:
    out, prev = [], "O"
    for t in tags:
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            t = "B-" + t[2:]
        out.append(t)
        prev = t
    return out


def word_predictions(logits: torch.Tensor, feats: list[dict]) -> list[list[str]]:
    """Sub-word logits (b, n, tags) -> one tag per original word (first sub-word)."""
    ids = logits.argmax(-1).tolist()
    out = []
    for row, f in zip(ids, feats):
        tags = ["O"] * f["n_words"]  # words cut off by truncation stay "O"
        seen = set()
        for pos, w in enumerate(f["word_ids"]):
            if w is not None and w not in seen:
                tags[w] = ID2TAG[row[pos]]
                seen.add(w)
        out.append(repair_bio(tags))
    return out


LABELS = {"num_labels": len(BIO_TAGS), "id2label": dict(ID2TAG), "label2id": dict(TAG2ID)}
