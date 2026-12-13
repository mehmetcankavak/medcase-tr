import itertools
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch
except ImportError:  # the data-tool tests run without torch
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class TestCRF(unittest.TestCase):
    def setUp(self):
        from medcase.bilstm_crf import CRF
        torch.manual_seed(0)
        self.n = 4
        self.crf = CRF(self.n, bio_constraints=False)
        with torch.no_grad():
            self.crf.transitions.normal_()
            self.crf.start.normal_()
            self.crf.end.normal_()
        self.em = torch.randn(2, 4, self.n)
        self.mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)

    def _brute(self, b):
        length = int(self.mask[b].sum())
        scores = {}
        for path in itertools.product(range(self.n), repeat=length):
            tags = torch.tensor([list(path) + [0] * (4 - length)])
            s = self.crf._score(self.em[b:b + 1], tags, self.mask[b:b + 1])
            scores[path] = s.item()
        return scores

    def test_partition_matches_brute_force(self):
        logz = self.crf._log_partition(self.em, self.mask)
        for b in range(2):
            brute = torch.logsumexp(torch.tensor(list(self._brute(b).values())), 0).item()
            self.assertAlmostEqual(logz[b].item(), brute, places=4)

    def test_viterbi_matches_brute_force(self):
        paths = self.crf.decode(self.em, self.mask)
        for b in range(2):
            scores = self._brute(b)
            self.assertEqual(tuple(paths[b]), max(scores, key=scores.get))

    def test_bio_constraints(self):
        from medcase.bilstm_crf import CRF
        from medcase.labels import BIO_TAGS, ID2TAG, bio_errors
        crf = CRF(len(BIO_TAGS), bio_constraints=True)
        em = torch.randn(3, 7, len(BIO_TAGS)) * 3
        for p in crf.decode(em, torch.ones(3, 7, dtype=torch.bool)):
            self.assertEqual(bio_errors([ID2TAG[i] for i in p]), [])


@unittest.skipIf(torch is None, "torch not installed")
class TestBiLSTMCRF(unittest.TestCase):
    def test_overfits_one_sentence(self):
        from medcase.bilstm_crf import BiLSTMCRF, Vocab, encode_batch
        from medcase.labels import ID2TAG
        torch.manual_seed(0)
        data = [(["Hasta", "12.03.2025", "tarihinde", "Acil", "Servise", "başvurdu", "."],
                 ["B-KİŞİ_ROLÜ", "B-TARİH", "O", "B-BİRİM", "I-BİRİM", "O", "O"])]
        wv, cv = Vocab.build([data[0][0]])
        model = BiLSTMCRF(len(wv), len(cv), hidden=32, dropout=0.0)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        w, c, m, t = encode_batch(data, wv, cv)
        for _ in range(60):
            opt.zero_grad()
            model.loss(w, c, m, t).backward()
            opt.step()
        self.assertEqual([ID2TAG[i] for i in model.predict(w, c, m)[0]], data[0][1])


@unittest.skipIf(torch is None, "torch not installed")
class TestBertAlignment(unittest.TestCase):
    def test_first_subword_labels(self):
        from transformers import BertTokenizerFast
        from medcase.bert_ner import encode, repair_bio, word_predictions
        from medcase.labels import TAG2ID
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "acil", "servis", "##e", "hasta"]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
            tok = BertTokenizerFast(str(Path(d) / "vocab.txt"), do_lower_case=True)
        f = encode([(["Hasta", "Acil", "Servise"], ["B-KİŞİ_ROLÜ", "B-BİRİM", "I-BİRİM"])], tok)[0]
        # [CLS] hasta acil servis ##e [SEP]
        self.assertEqual(f["labels"], [-100, TAG2ID["B-KİŞİ_ROLÜ"], TAG2ID["B-BİRİM"], TAG2ID["I-BİRİM"], -100, -100])
        logits = torch.zeros(1, len(f["input_ids"]), len(TAG2ID))
        for pos, lab in enumerate(f["labels"]):
            if lab >= 0:
                logits[0, pos, lab] = 1.0
        self.assertEqual(word_predictions(logits, [f])[0], ["B-KİŞİ_ROLÜ", "B-BİRİM", "I-BİRİM"])
        self.assertEqual(repair_bio(["O", "I-TANI", "I-TANI"]), ["O", "B-TANI", "I-TANI"])


if __name__ == "__main__":
    unittest.main()
