import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medcase.agreement import agreement_report, cohen_kappa, entities  # noqa: E402
from medcase.conll import ConllError, read_conll, write_conll  # noqa: E402
from medcase.labels import BIO_TAGS, bio_errors  # noqa: E402
from medcase.split import split_by_case  # noqa: E402

SAMPLE = ROOT / "data" / "sample" / "sample.conll"


class TestLabels(unittest.TestCase):
    def test_tag_count(self):
        self.assertEqual(len(BIO_TAGS), 15)

    def test_bio_errors(self):
        self.assertEqual(bio_errors(["O", "I-TANI"]), [1])
        self.assertEqual(bio_errors(["B-TANI", "I-İLAÇ"]), [1])
        self.assertEqual(bio_errors(["B-TANI", "I-TANI", "O"]), [])


class TestConll(unittest.TestCase):
    def test_read_sample(self):
        docs = read_conll(SAMPLE)
        self.assertEqual(len(docs), 6)
        self.assertEqual(docs[0].case_id, "C01")
        self.assertEqual(docs[0].sentences[0].tokens[0], "Hasta")

    def test_roundtrip(self):
        docs = read_conll(SAMPLE)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.conll"
            write_conll(docs, p)
            again = read_conll(p)
        self.assertEqual([x.sentences for x in docs], [x.sentences for x in again])

    def test_bad_tag_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.conll"
            p.write_text("# doc_id = X\n# case_id = C\nHasta\tB-PERSON\n", encoding="utf-8")
            with self.assertRaises(ConllError):
                read_conll(p)


class TestSplit(unittest.TestCase):
    def test_no_case_leak(self):
        splits = split_by_case(read_conll(SAMPLE))
        cases = [{d.case_id for d in part} for part in splits.values()]
        self.assertFalse(cases[0] & cases[1] or cases[0] & cases[2] or cases[1] & cases[2])
        self.assertTrue(all(splits.values()))


class TestAgreement(unittest.TestCase):
    def test_kappa_perfect_and_textbook(self):
        self.assertEqual(cohen_kappa(list("aabb"), list("aabb")), 1.0)
        # 2x2 example: p_o = 0.7, p_e = 0.5 -> kappa = 0.4
        a = ["y"] * 5 + ["n"] * 5
        b = ["y"] * 4 + ["n"] + ["y"] * 2 + ["n"] * 3
        self.assertAlmostEqual(cohen_kappa(a, b), 0.4)

    def test_entities(self):
        tags = ["B-TARİH", "I-TARİH", "O", "B-SAAT", "B-BİRİM", "I-BİRİM"]
        self.assertEqual(entities(tags), {(0, 2, "TARİH"), (3, 4, "SAAT"), (4, 6, "BİRİM")})

    def test_self_agreement(self):
        docs = read_conll(SAMPLE)
        r = agreement_report(docs, docs)
        self.assertEqual(r["kappa"], 1.0)
        self.assertEqual(r["entity_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
