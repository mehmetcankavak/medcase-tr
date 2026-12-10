#!/usr/bin/env bash
# Create the MedCase-TR project in a local Label Studio for the first user and import the tasks.
# Run once after signing up at http://localhost:8080. Usage: bash scripts/labelstudio_setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv-labelstudio/bin/python"
LS_DIR="$("$PY" -c 'import label_studio, os; print(os.path.dirname(label_studio.__file__))')"
python3 "$ROOT/scripts/labelstudio_import.py" --src "$ROOT/data/synthetic" --out "$ROOT/labelstudio/tasks.json"
cd "$LS_DIR"
MEDCASE_ROOT="$ROOT" DJANGO_SETTINGS_MODULE=core.settings.label_studio "$PY" manage.py shell <<'PYEOF'
import json, os
from django.contrib.auth import get_user_model
from projects.models import Project
from tasks.models import Task
root = os.environ["MEDCASE_ROOT"]
user = get_user_model().objects.order_by("id").first()
cfg = open(f"{root}/labelstudio/labeling_config.xml", encoding="utf-8").read()
proj, created = Project.objects.get_or_create(
    title="MedCase-TR v1 (30 belge)", organization=user.active_organization,
    defaults={"created_by": user, "label_config": cfg})
if created:
    tasks = json.load(open(f"{root}/labelstudio/tasks.json", encoding="utf-8"))
    Task.objects.bulk_create([Task(data=t["data"], project=proj) for t in tasks])
print("project", proj.id, "created" if created else "already exists",
      "tasks", Task.objects.filter(project=proj).count())
PYEOF
