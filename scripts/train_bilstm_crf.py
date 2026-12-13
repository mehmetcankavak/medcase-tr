"""Train and evaluate the BiLSTM-CRF on MedCase-TR (case-level split, several seeds, learning curve).

Example (Colab, after exporting annotations to data/annotated/):
    python scripts/train_bilstm_crf.py --conll data/annotated/*.conll --seeds 13 42 87 \
        --fracs 0.25 0.5 1.0 --out outputs/bilstm_crf.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import torch

from medcase.bilstm_crf import BiLSTMCRF, Vocab, encode_batch
from medcase.labels import ID2TAG
from medcase.ner_data import (evaluate, load_docs, make_split, sentences, subsample_docs,
                              write_predictions)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict(model, data, wv, cv, device, bs=32):
    model.eval()
    out = []
    for i in range(0, len(data), bs):
        words, chars, mask, _ = encode_batch(data[i:i + bs], wv, cv)
        paths = model.predict(words.to(device), chars.to(device), mask.to(device))
        out += [[ID2TAG[t] for t in p] for p in paths]
    return out


def run(train_s, dev_s, test_s, seed, args, device):
    set_seed(seed)
    train = [(s.tokens, s.tags) for s in train_s]
    dev = [(s.tokens, s.tags) for s in dev_s]
    test = [(s.tokens, s.tags) for s in test_s]
    wv, cv = Vocab.build([t for t, _ in train])
    model = BiLSTMCRF(len(wv), len(cv), hidden=args.hidden, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_f1, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        for i in range(0, len(train), args.batch):
            words, chars, mask, tags = encode_batch(train[i:i + args.batch], wv, cv, args.word_dropout)
            loss = model.loss(words.to(device), chars.to(device), mask.to(device), tags.to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        dev_f1 = evaluate([t for _, t in dev], predict(model, dev, wv, cv, device))["f1"]
        if dev_f1 > best_f1:
            best_f1, bad = dev_f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    pred = predict(model, test, wv, cv, device)
    res = evaluate([t for _, t in test], pred)
    res.update(seed=seed, dev_f1=best_f1, epochs_run=epoch, train_time_s=round(time.time() - t0, 1),
               n_params=sum(p.numel() for p in model.parameters()))
    return res, pred


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conll", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 87])
    ap.add_argument("--fracs", nargs="+", type=float, default=[1.0], help="training fractions for the learning curve")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=100)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--word-dropout", type=float, default=0.05)
    ap.add_argument("--out", default="outputs/bilstm_crf.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = make_split(load_docs(args.conll), args.split_seed)
    for name, part in split.items():
        print(f"{name}: cases={sorted({d.case_id for d in part})} docs={len(part)}")
    results = []
    for frac in args.fracs:
        train_docs = subsample_docs(split["train"], frac)
        for seed in args.seeds:
            res, pred = run(sentences(train_docs), sentences(split["dev"]), sentences(split["test"]),
                            seed, args, device)
            res.update(model="BiLSTM-CRF", train_frac=frac, train_docs=len(train_docs))
            results.append(res)
            if frac == 1.0 and seed == args.seeds[0]:
                write_predictions(sentences(split["test"]), pred, args.out.replace(".json", "_test_pred.tsv"))
            print(f"frac={frac:.2f} seed={seed} test F1={res['f1']:.3f} (dev {res['dev_f1']:.3f}, "
                  f"{res['epochs_run']} epochs, {res['train_time_s']}s)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {len(results)} runs -> {args.out}")


if __name__ == "__main__":
    main()
