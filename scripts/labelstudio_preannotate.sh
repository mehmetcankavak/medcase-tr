#!/usr/bin/env bash
# Load rule-based pre-annotations into the local Label Studio project as predictions.
# Annotators then review and correct them. Usage: bash scripts/labelstudio_preannotate.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv-labelstudio/bin/python"
LS_DIR="$("$PY" -c 'import label_studio, os; print(os.path.dirname(label_studio.__file__))')"
python3 - "$ROOT" <<'PYEOF'
import csv, json, sys
root = sys.argv[1]
sys.path.insert(0, f"{root}/src")
from medcase.preannotate import preannotate, to_labelstudio_result
out = {}
for r in csv.DictReader(open(f"{root}/data/synthetic/cases.csv", encoding="utf-8")):
    text = open(f"{root}/data/synthetic/{r['file']}", encoding="utf-8").read()
    out[r["doc_id"]] = to_labelstudio_result(text, preannotate(text))
json.dump(out, open(f"{root}/labelstudio/predictions_rules_v1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{sum(map(len, out.values()))} pre-annotations for {len(out)} documents")
PYEOF
cd "$LS_DIR"
MEDCASE_ROOT="$ROOT" DJANGO_SETTINGS_MODULE=core.settings.label_studio "$PY" manage.py shell <<'PYEOF'
import json, os
from projects.models import Project
from tasks.models import Prediction, Task
root = os.environ["MEDCASE_ROOT"]
preds = json.load(open(f"{root}/labelstudio/predictions_rules_v1.json", encoding="utf-8"))
proj = Project.objects.get(title="MedCase-TR v1 (30 belge)")
Prediction.objects.filter(project=proj, model_version="rules-v1").delete()
n = 0
for task in Task.objects.filter(project=proj):
    result = preds.get(task.data.get("doc_id"))
    if result is not None:
        Prediction.objects.create(task=task, project=proj, result=result, model_version="rules-v1", score=0.5)
        n += 1
proj.model_version = "rules-v1"
proj.show_collab_predictions = True
proj.save()
print("predictions loaded:", n)
PYEOF
