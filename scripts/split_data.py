"""Split a CoNLL file into train/dev/test at case-file level."""
import argparse
from collections import Counter

import _path  # noqa: F401
from medcase.conll import read_conll, write_conll
from medcase.split import split_by_case


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("conll", nargs="+", help="annotated CoNLL file(s)")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    docs = [d for p in args.conll for d in read_conll(p)]
    splits = split_by_case(docs, seed=args.seed)
    for name, part in splits.items():
        write_conll(part, f"{args.out}/{name}.conll")
        n_tok = sum(len(s.tokens) for d in part for s in d.sentences)
        ents = Counter(t[2:] for d in part for s in d.sentences for t in s.tags if t.startswith("B-"))
        print(f"{name:5s} cases={len({d.case_id for d in part}):3d} docs={len(part):4d} "
              f"tokens={n_tok:6d} entities={dict(ents)}")


if __name__ == "__main__":
    main()
