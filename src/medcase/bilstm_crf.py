"""BiLSTM-CRF with character-level word features (Lample et al., 2016), written from scratch.

Word representation = word embedding + final states of a character BiLSTM. Character
features matter for Turkish: "servise", "serviste", "servisten" share the stem "servis".
The CRF layer (forward algorithm + Viterbi) is implemented here instead of a library so
that it can be explained in the report.
"""
from collections import Counter

import torch
from torch import nn

from .labels import BIO_TAGS, TAG2ID

PAD, UNK = "<pad>", "<unk>"
NEG = -1e4


def lower_tr(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def norm_word(w: str) -> str:
    """Lower-case and map every digit to 0, so dates and doses share word vectors."""
    return "".join("0" if c.isdigit() else c for c in lower_tr(w))


class Vocab:
    def __init__(self, items: Counter, min_freq: int = 1):
        self.itos = [PAD, UNK] + sorted(k for k, c in items.items() if c >= min_freq)
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def get(self, s: str) -> int:
        return self.stoi.get(s, 1)

    @classmethod
    def build(cls, token_lists: list[list[str]], min_freq: int = 1) -> tuple["Vocab", "Vocab"]:
        words = Counter(norm_word(t) for toks in token_lists for t in toks)
        chars = Counter(c for toks in token_lists for t in toks for c in t)
        return cls(words, min_freq), cls(chars, 1)


def bio_transition_mask(tags: list[str] = BIO_TAGS) -> tuple[torch.Tensor, torch.Tensor]:
    """Allowed transitions under BIO: I-X may only follow B-X or I-X, and cannot start a sentence."""
    n = len(tags)
    allowed = torch.ones(n, n, dtype=torch.bool)  # allowed[i, j]: tag i -> tag j
    start = torch.ones(n, dtype=torch.bool)
    for j, tj in enumerate(tags):
        if tj.startswith("I-"):
            start[j] = False
            for i, ti in enumerate(tags):
                if ti == "O" or ti[2:] != tj[2:]:
                    allowed[i, j] = False
    return allowed, start


class CRF(nn.Module):
    """Linear-chain CRF. Emissions: (batch, seq, tags); mask: (batch, seq) bool, first column True."""

    def __init__(self, num_tags: int, bio_constraints: bool = True):
        super().__init__()
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))
        self.start = nn.Parameter(torch.zeros(num_tags))
        self.end = nn.Parameter(torch.zeros(num_tags))
        allowed, start_ok = bio_transition_mask() if bio_constraints else (
            torch.ones(num_tags, num_tags, dtype=torch.bool), torch.ones(num_tags, dtype=torch.bool))
        self.register_buffer("trans_bias", (~allowed).float() * NEG)
        self.register_buffer("start_bias", (~start_ok).float() * NEG)

    def _trans(self):
        return self.transitions + self.trans_bias, self.start + self.start_bias

    def _score(self, em, tags, mask):
        trans, start = self._trans()
        b, t, _ = em.shape
        idx = torch.arange(b, device=em.device)
        score = start[tags[:, 0]] + em[idx, 0, tags[:, 0]]
        for i in range(1, t):
            step = trans[tags[:, i - 1], tags[:, i]] + em[idx, i, tags[:, i]]
            score = score + step * mask[:, i]
        last = tags[idx, mask.sum(1) - 1]
        return score + self.end[last]

    def _log_partition(self, em, mask):
        trans, start = self._trans()
        alpha = start + em[:, 0]  # (b, tags)
        for i in range(1, em.size(1)):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + trans.unsqueeze(0), dim=1) + em[:, i]
            alpha = torch.where(mask[:, i].unsqueeze(1), nxt, alpha)
        return torch.logsumexp(alpha + self.end, dim=1)

    def nll(self, em, tags, mask):
        """Mean negative log-likelihood of the gold tag sequences."""
        return (self._log_partition(em, mask) - self._score(em, tags, mask)).mean()

    @torch.no_grad()
    def decode(self, em, mask) -> list[list[int]]:
        trans, start = self._trans()
        score = start + em[:, 0]
        history = []
        for i in range(1, em.size(1)):
            best, arg = (score.unsqueeze(2) + trans.unsqueeze(0)).max(dim=1)
            nxt = best + em[:, i]
            score = torch.where(mask[:, i].unsqueeze(1), nxt, score)
            history.append(arg)
        score = score + self.end
        lengths = mask.sum(1).tolist()
        paths = []
        for b in range(em.size(0)):
            best = int(score[b].argmax())
            path = [best]
            for i in range(lengths[b] - 1, 0, -1):
                best = int(history[i - 1][b, best])
                path.append(best)
            paths.append(path[::-1])
        return paths


class BiLSTMCRF(nn.Module):
    def __init__(self, n_words: int, n_chars: int, n_tags: int = len(BIO_TAGS),
                 word_dim: int = 100, char_dim: int = 25, char_hidden: int = 25,
                 hidden: int = 100, dropout: float = 0.5, bio_constraints: bool = True):
        super().__init__()
        self.word_emb = nn.Embedding(n_words, word_dim, padding_idx=0)
        self.char_emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.char_lstm = nn.LSTM(char_dim, char_hidden, batch_first=True, bidirectional=True)
        self.lstm = nn.LSTM(word_dim + 2 * char_hidden, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, n_tags)
        self.crf = CRF(n_tags, bio_constraints)

    def _char_features(self, chars):  # chars: (b, t, max_chars)
        b, t, c = chars.shape
        flat = chars.view(b * t, c)
        lengths = (flat != 0).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.char_emb(flat), lengths,
                                                   batch_first=True, enforce_sorted=False)
        _, (h, _) = self.char_lstm(packed)  # h: (2, b*t, char_hidden)
        return torch.cat([h[0], h[1]], dim=1).view(b, t, -1)

    def emissions(self, words, chars, mask):
        x = torch.cat([self.word_emb(words), self._char_features(chars)], dim=2)
        x = self.drop(x)
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=words.size(1))
        return self.out(self.drop(out))

    def loss(self, words, chars, mask, tags):
        return self.crf.nll(self.emissions(words, chars, mask), tags, mask)

    def predict(self, words, chars, mask) -> list[list[int]]:
        return self.crf.decode(self.emissions(words, chars, mask), mask)


def encode_batch(batch: list[tuple[list[str], list[str]]], wv: Vocab, cv: Vocab,
                 word_dropout: float = 0.0, max_chars: int = 30):
    """Pad a list of (tokens, tags) into tensors. word_dropout replaces rare training words with <unk>."""
    t = max(len(toks) for toks, _ in batch)
    c = min(max_chars, max(len(w) for toks, _ in batch for w in toks))
    words = torch.zeros(len(batch), t, dtype=torch.long)
    chars = torch.zeros(len(batch), t, c, dtype=torch.long)
    tags = torch.zeros(len(batch), t, dtype=torch.long)
    mask = torch.zeros(len(batch), t, dtype=torch.bool)
    for i, (toks, tg) in enumerate(batch):
        for j, w in enumerate(toks):
            wid = wv.get(norm_word(w))
            if word_dropout and torch.rand(1).item() < word_dropout:
                wid = 1
            words[i, j] = wid
            for k, ch in enumerate(w[:c]):
                chars[i, j, k] = cv.get(ch)
            tags[i, j] = TAG2ID[tg[j]] if tg else 0
            mask[i, j] = True
    return words, chars, mask, tags
