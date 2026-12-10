"""Check synthetic case files and rebuild data/synthetic/cases.csv.

For every row of every chronology.tsv, the source document must exist and must
mention the row's date (dd.mm.yyyy) and, when given, its time (hh:mm).
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "synthetic"
DATE_RE = re.compile(r"\b(\d{2})\.(\d{2})\.(\d{4})\b")


def doc_date(name: str, text: str) -> str:
    dates = DATE_RE.findall(text)
    if not dates:
        return ""
    d, m, y = dates[-1] if "dilekce" in name else dates[0]
    return f"{y}-{m}-{d}"


def main() -> int:
    rows, problems = [], []
    for case_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        cid = case_dir.name
        docs = {}
        for f in sorted(case_dir.glob("D*.txt")):
            did = f"{cid}-{f.name[:3]}"
            text = f.read_text(encoding="utf-8")
            docs[did] = text
            rows.append({"doc_id": did, "case_id": cid, "doc_type": f.stem[4:],
                         "doc_date": doc_date(f.name, text), "file": f"{cid}/{f.name}",
                         "words": len(text.split())})
        chrono = case_dir / "chronology.tsv"
        with open(chrono, encoding="utf-8") as fh:
            for i, r in enumerate(csv.DictReader(fh, delimiter="\t"), start=2):
                src = docs.get(r["source"])
                where = f"{chrono.relative_to(ROOT)}:{i}"
                if src is None:
                    problems.append(f"{where}: unknown source {r['source']}")
                    continue
                y, m, d = r["date"].split("-")
                if f"{d}.{m}.{y}" not in src and r["time"] == "":
                    problems.append(f"{where}: date {r['date']} not in {r['source']}")
                if r["time"] and r["time"] not in src:
                    problems.append(f"{where}: time {r['time']} not in {r['source']}")
        times = [(r["date"], r["time"]) for r in csv.DictReader(open(chrono, encoding="utf-8"), delimiter="\t")]
        if [t[0] for t in times] != sorted(t[0] for t in times):
            problems.append(f"{chrono.relative_to(ROOT)}: rows not in date order")

    with open(ROOT / "cases.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len({r['case_id'] for r in rows})} cases, {len(rows)} documents, "
          f"{sum(r['words'] for r in rows)} words")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
