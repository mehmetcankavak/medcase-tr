"""Inter-annotator agreement between two CoNLL files of the same documents."""
import argparse

import _path  # noqa: F401
from medcase.agreement import agreement_report
from medcase.conll import read_conll


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("annotator_a")
    ap.add_argument("annotator_b")
    args = ap.parse_args()
    r = agreement_report(read_conll(args.annotator_a), read_conll(args.annotator_b))
    print(f"tokens compared : {r['tokens']}")
    print(f"Cohen's kappa   : {r['kappa']:.3f}  (target >= 0.80)")
    print(f"entity F1       : {r['entity_f1']:.3f}")


if __name__ == "__main__":
    main()
