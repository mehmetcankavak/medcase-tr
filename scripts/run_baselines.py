"""Rule-based and CRF baselines on the same case-level split and training fractions as the neural models.

    python scripts/run_baselines.py --conll data/annotated/*.conll --fracs 0.25 0.5 1.0 --out outputs/baselines.json
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import _path  # noqa: F401
import sklearn_crfsuite

from medcase.crf_features import sent_features
from medcase.labelstudio import spans_to_document
from medcase.ner_data import (evaluate, load_docs, make_split, sentences, subsample_docs,
                              write_predictions)
from medcase.preannotate import preannotate


def rules_predict(sents):
    """Run the rule pre-annotator on each sentence (tokens joined by spaces) and map back to tags."""
    preds = []
    for s in sents:
        text = " ".join(s.tokens)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            doc = spans_to_document(text, preannotate(text), "x", "x")
        toks = [t for sent in doc.sentences for t in sent.tokens]
        tags = [t for sent in doc.sentences for t in sent.tags]
        # Re-tokenizing joined tokens gives the same tokens; fall back to "O" if not.
        preds.append(tags if toks == s.tokens else ["O"] * len(s.tokens))
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conll", nargs="+", required=True)
    ap.add_argument("--fracs", nargs="+", type=float, default=[1.0])
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/baselines.json")
    args = ap.parse_args()

    split = make_split(load_docs(args.conll), args.split_seed)
    test = sentences(split["test"])
    gold = [s.tags for s in test]
    results = []

    pred = rules_predict(test)
    res = evaluate(gold, pred)
    res.update(model="Rules", train_frac=0.0, train_docs=0, seed=0)
    results.append(res)
    write_predictions(test, pred, args.out.replace(".json", "_rules_test_pred.tsv"))
    print(f"Rules: test F1={res['f1']:.3f}")

    for frac in args.fracs:
        train = sentences(subsample_docs(split["train"], frac))
        t0 = time.time()
        crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=200,
                                   all_possible_transitions=True)
        crf.fit([sent_features(s.tokens) for s in train], [s.tags for s in train])
        pred = crf.predict([sent_features(s.tokens) for s in test])
        res = evaluate(gold, pred)
        res.update(model="CRF", train_frac=frac, train_docs=len(subsample_docs(split["train"], frac)),
                   seed=0, train_time_s=round(time.time() - t0, 1))
        results.append(res)
        if frac == 1.0:
            write_predictions(test, pred, args.out.replace(".json", "_crf_test_pred.tsv"))
        print(f"CRF frac={frac:.2f}: test F1={res['f1']:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
