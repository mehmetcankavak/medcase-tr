"""Fine-tune a Turkish BERT for MedCase-TR NER (case-level split, several seeds, learning curve).

Example (Colab T4):
    python scripts/train_bert.py --conll data/annotated/*.conll \
        --model dbmdz/bert-base-turkish-cased --name BERTurk \
        --seeds 13 42 87 --fracs 0.25 0.5 1.0 --out outputs/berturk.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from medcase.bert_ner import LABELS, collate, encode, word_predictions
from medcase.ner_data import (evaluate, load_docs, make_split, sentences, subsample_docs,
                              write_predictions)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, feats, pad_id, device, bs=32):
    model.eval()
    out = []
    for i in range(0, len(feats), bs):
        chunk = feats[i:i + bs]
        ids, att, _ = collate(chunk, pad_id)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        out += word_predictions(logits.float().cpu(), chunk)
    return out


def run(train_s, dev_s, test_s, seed, args, tok, device):
    set_seed(seed)
    model = AutoModelForTokenClassification.from_pretrained(args.model, **LABELS).to(device)
    pad = tok.pad_token_id
    train = encode([(s.tokens, s.tags) for s in train_s], tok, args.max_len)
    dev = encode([(s.tokens, s.tags) for s in dev_s], tok, args.max_len)
    test = encode([(s.tokens, s.tags) for s in test_s], tok, args.max_len)
    steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best_f1, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        for i in range(0, len(train), args.batch):
            ids, att, lab = collate(train[i:i + args.batch], pad)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device)).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        dev_f1 = evaluate([s.tags for s in dev_s], predict(model, dev, pad, device))["f1"]
        if dev_f1 > best_f1:
            best_f1, bad = dev_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    pred = predict(model, test, pad, device)
    res = evaluate([s.tags for s in test_s], pred)
    res.update(seed=seed, dev_f1=best_f1, epochs_run=epoch, train_time_s=round(time.time() - t0, 1),
               n_params=sum(p.numel() for p in model.parameters()))
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return res, pred


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conll", nargs="+", required=True)
    ap.add_argument("--model", default="dbmdz/bert-base-turkish-cased")
    ap.add_argument("--name", default="BERTurk", help="model name used in the results table")
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 87])
    ap.add_argument("--fracs", nargs="+", type=float, default=[1.0])
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out", default="outputs/berturk.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    split = make_split(load_docs(args.conll), args.split_seed)
    for name, part in split.items():
        print(f"{name}: cases={sorted({d.case_id for d in part})} docs={len(part)}")
    results = []
    for frac in args.fracs:
        train_docs = subsample_docs(split["train"], frac)
        for seed in args.seeds:
            res, pred = run(sentences(train_docs), sentences(split["dev"]), sentences(split["test"]),
                            seed, args, tok, device)
            res.update(model=args.name, train_frac=frac, train_docs=len(train_docs))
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
