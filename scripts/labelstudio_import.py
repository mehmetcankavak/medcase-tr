"""Write the Label Studio import file (one task per synthetic document)."""
import argparse
import json

import _path  # noqa: F401
from medcase.labelstudio import build_import


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/synthetic")
    ap.add_argument("--out", default="labelstudio/tasks.json")
    args = ap.parse_args()
    tasks = build_import(args.src)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(tasks, fh, ensure_ascii=False, indent=1)
    print(f"{len(tasks)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
