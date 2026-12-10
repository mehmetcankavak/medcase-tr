"""Convert a Label Studio JSON export to CoNLL, one file per annotator."""
import argparse

import _path  # noqa: F401
from medcase.conll import write_conll
from medcase.labelstudio import export_to_documents


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export_json")
    ap.add_argument("--out", default="data/annotated")
    args = ap.parse_args()
    for who, docs in export_to_documents(args.export_json).items():
        path = f"{args.out}/annotator_{who}.conll"
        write_conll(docs, path)
        n = sum(t.startswith("B-") for d in docs for s in d.sentences for t in s.tags)
        print(f"annotator {who}: {len(docs)} docs, {n} entities -> {path}")


if __name__ == "__main__":
    main()
