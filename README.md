# MedCase-TR

A Turkish dataset and fine-tuned models for event extraction and source-grounded
summarization of medical investigation documents.

ENG4001 Graduation Project, Haliç University.
Students: Mehmet Can Kavak, Neriman Akça. Advisor: Dr. Öğr. Üyesi Eyüp Kaan Ülgen.

## What this project does

Hospital complaint investigations require an investigator to read many medical and
administrative documents (epicrisis, examination notes, lab results, statements,
expert reports) and write a preliminary report. This project builds:

1. **MedCase-TR**: a hand-annotated Turkish dataset of synthetic but realistic
   documents with 7 entity types: `TARİH`, `SAAT`, `BİRİM`, `KİŞİ_ROLÜ`, `İŞLEM`,
   `TANI`, `İLAÇ`.
2. **NER models** compared under limited data: CRF, BiLSTM-CRF (from scratch, PyTorch),
   fine-tuned BERTurk / BioBERTurk.
3. **Event–date linking** to build a chronology (Project II).
4. **Source-grounded summarization**: a small open LLM fine-tuned with QLoRA, where every
   sentence cites its source document and page (Project II).

No real patient data is used. All documents are written by the team.

## Repository layout

```
data/
  sample/            small example files (safe to commit)
  raw/               documents in progress (git-ignored)
  annotated/         exported CoNLL files (git-ignored until release)
docs/                annotation guideline and notes
notebooks/           Colab / Kaggle notebooks
scripts/             command-line entry points
src/medcase/         library code
tests/               unit tests (stdlib unittest)
```

## Data format

Annotated files are CoNLL: one token and its BIO tag per line, separated by a tab,
a blank line between sentences. A line `# doc_id = ...` starts each document and
`# case_id = ...` names the case file it belongs to (used for the file-level split).
See `data/sample/sample.conll`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/split_data.py data/sample/sample.conll --out data/splits
python scripts/agreement.py annotator_a.conll annotator_b.conll
python scripts/train_crf.py --train data/splits/train.conll --test data/splits/test.conll
```

On Colab or Kaggle, open `notebooks/00_gpu_check.ipynb` first to confirm a GPU is available.

## NER model comparison

All models use the same case-level split, the same training fractions (learning curve) and
entity-level F1 (seqeval). Neural models are run with 3 seeds and early stopping on dev F1.

```bash
F=data/annotated/*.conll
python scripts/run_baselines.py   --conll $F --fracs 0.25 0.5 1.0 --out outputs/baselines.json
python scripts/train_bilstm_crf.py --conll $F --seeds 13 42 87 --fracs 0.25 0.5 1.0 --out outputs/bilstm_crf.json
python scripts/train_bert.py      --conll $F --model dbmdz/bert-base-turkish-cased --name BERTurk \
    --seeds 13 42 87 --fracs 0.25 0.5 1.0 --out outputs/berturk.json
python scripts/compare_ner.py outputs/*.json --out outputs/comparison
```

`notebooks/01_ner_models.ipynb` runs the whole comparison on a Colab T4 GPU, including error analysis.

- `src/medcase/bilstm_crf.py`: character BiLSTM + word BiLSTM + CRF written from scratch (BIO-constrained Viterbi).
- `src/medcase/bert_ner.py`: first-sub-word label alignment for BERTurk and BIO repair of predictions.
- `src/medcase/ner_data.py`: shared split, learning-curve subsets, evaluation and prediction files.

## Evaluation

- NER: entity-level F1 with `seqeval`, mean of 3 seeds.
- Inter-annotator agreement: token-level Cohen's kappa on the 10% double-annotated set
  (target ≥ 0.80).
- Data split: 70 / 15 / 15 at case-file level, so documents of one case never appear in two splits.

## Annotation guideline

The guideline (Turkish) is maintained as a shared document; a link is in `docs/annotation_guideline.md`.

## Annotation with Label Studio

```bash
python3.10 -m venv .venv-labelstudio
.venv-labelstudio/bin/pip install label-studio "sentry-sdk<3"
.venv-labelstudio/bin/label-studio start --port 8080
python scripts/labelstudio_import.py          # writes labelstudio/tasks.json
```

Run `bash scripts/labelstudio_setup.sh` once after signing up: it creates the project with the
7-label config and imports the 30 documents. Optionally run
`bash scripts/labelstudio_preannotate.sh` to load rule-based pre-annotations
(`src/medcase/preannotate.py`) that annotators review and correct. Keep pre-annotations
off for the double-annotated agreement set. After annotating, export as JSON and run:

```bash
python scripts/labelstudio_export.py export.json --out data/annotated
python scripts/agreement.py data/annotated/annotator_1.conll data/annotated/annotator_2.conll
```
