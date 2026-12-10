import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medcase.labelstudio import build_import, export_to_documents, spans_to_document  # noqa: E402
from medcase.tokenize import split_sentences, tokenize  # noqa: E402


class TestTokenize(unittest.TestCase):
    def test_keeps_dates_times_suffixes(self):
        toks = [t for t, _, _ in tokenize("12.03.2025 saat 23:40'ta BT'de 2.840 ng/L.")]
        self.assertEqual(toks, ["12.03.2025", "saat", "23:40'ta", "BT'de", "2.840", "ng", "/", "L", "."])

    def test_no_split_after_title(self):
        text = "Dr. Can Aksoy muayene etti. Hasta taburcu edildi."
        toks = tokenize(text)
        self.assertEqual(len(split_sentences(text, toks)), 2)


class TestSpans(unittest.TestCase):
    def test_bio_from_char_spans(self):
        text = "Hasta 12.03.2025 tarihinde Acil Servise başvurdu."
        spans = [(0, 5, "KİŞİ_ROLÜ"), (6, 16, "TARİH"), (27, 39, "BİRİM")]
        doc = spans_to_document(text, spans, "X", "C")
        self.assertEqual(doc.sentences[0].tags,
                         ["B-KİŞİ_ROLÜ", "B-TARİH", "O", "B-BİRİM", "I-BİRİM", "O", "O"])

    def test_export_per_annotator(self):
        text = "Hasta parasetamol aldı."
        task = {"data": {"text": text, "doc_id": "D1", "case_id": "C1"}, "annotations": [
            {"completed_by": 1, "result": [{"type": "labels", "value": {"start": 6, "end": 17, "labels": ["İLAÇ"]}}]},
            {"completed_by": 2, "result": []},
        ]}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "export.json"
            p.write_text(json.dumps([task]), encoding="utf-8")
            out = export_to_documents(p)
        self.assertEqual(out["1"][0].sentences[0].tags, ["O", "B-İLAÇ", "O", "O"])
        self.assertEqual(out["2"][0].sentences[0].tags, ["O", "O", "O", "O"])

    def test_import_has_all_docs(self):
        tasks = build_import(ROOT / "data" / "synthetic")
        self.assertEqual(len(tasks), 30)
        self.assertTrue(all(t["data"]["text"] for t in tasks))


if __name__ == "__main__":
    unittest.main()


class TestPreannotate(unittest.TestCase):
    def test_guideline_examples(self):
        from medcase.preannotate import preannotate
        text = ("BAŞLIK\n\nHasta 12.03.2025 tarihinde saat 23:40'ta Acil Servise karın ağrısı ile başvurdu. "
                "Nöbetçi hekim seftriakson 2 g IV verdi, BT'de perforasyon görüldü, hastaneye yatırıldı. "
                "Ateş 37,4 °C. Genel Cerrahi konsültasyonu istendi.")
        got = [(text[s:e], lab) for s, e, lab in preannotate(text)]
        self.assertEqual(got, [
            ("Hasta", "KİŞİ_ROLÜ"), ("12.03.2025", "TARİH"), ("23:40'ta", "SAAT"), ("Acil Servise", "BİRİM"),
            ("karın ağrısı", "TANI"), ("Nöbetçi hekim", "KİŞİ_ROLÜ"), ("seftriakson 2 g IV", "İLAÇ"),
            ("BT'de", "İŞLEM"), ("perforasyon", "TANI"), ("Genel Cerrahi konsültasyonu", "İŞLEM")])
