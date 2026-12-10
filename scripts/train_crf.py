"""Train and evaluate the CRF baseline. Reports entity-level F1 (seqeval)."""
import argparse
import pickle
from pathlib import Path

import _path  # noqa: F401
import sklearn_crfsuite
from seqeval.metrics import classification_report, f1_score

from medcase.conll import read_conll
from medcase.crf_features import sent_features


def load(path):
    sents = [s for d in read_conll(path) for s in d.sentences]
    return [sent_features(s.tokens) for s in sents], [s.tags for s in sents]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--c1", type=float, default=0.1)
    ap.add_argument("--c2", type=float, default=0.1)
    ap.add_argument("--save", default="outputs/crf.pkl")
    args = ap.parse_args()

    X_tr, y_tr = load(args.train)
    X_te, y_te = load(args.test)
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=args.c1, c2=args.c2,
                               max_iterations=200, all_possible_transitions=True)
    crf.fit(X_tr, y_tr)
    pred = crf.predict(X_te)
    print(classification_report(y_te, pred, digits=3, zero_division=0))
    print(f"micro F1: {f1_score(y_te, pred):.3f}")
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    with open(args.save, "wb") as f:
        pickle.dump(crf, f)


if __name__ == "__main__":
    main()
