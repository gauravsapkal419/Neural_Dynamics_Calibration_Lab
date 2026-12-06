"""Re-score saved transcripts and confirm the stored best errors are reproduced."""
import json
from pathlib import Path
from simfit.tasks import load_tasks
from simfit.replay import replay_record

tasks = {t["task_id"]: t for t in load_tasks("tasks/tasks_v1.json")}
recs = json.loads(Path("results/records.json").read_text())["records"]
bad = 0
for r in recs:
    if abs(replay_record(r, tasks[r["task_id"]]) - r["best_error"]) > 1e-9:
        bad += 1
print(f"replayed {len(recs)} records, mismatches: {bad}")
