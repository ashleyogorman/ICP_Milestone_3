import json
import sys
import numpy as np
from icp.scoring import score_runs

path = f"results/T3_respond_drift/{sys.argv[1]}"
drift_time = json.loads(open(f"{path}_summary.json").read())["drift_time"]
switch_time = float(sys.argv[2]) if len(sys.argv) > 2 else None
rows = sorted((json.loads(l) for l in open(f"{path}.jsonl")), key=lambda r: r["sent_at"])
errors = sum(not r["ok"] for r in rows)
rows = [r for r in rows if r["ok"]]

scores = score_runs([{"enhancement": "", "channel": "", "ocr": r["variant"], "card": r["card"], "result": r["detections"]} for r in rows])
scores["latency_ms"] = [r["latency_ms"] for r in rows]
scores["drifted"] = [drift_time is not None and r["sent_at"] >= drift_time for r in rows]
scores["switched"] = [switch_time is not None and r["sent_at"] >= switch_time for r in rows]

def stats(part):
    return {
        "cards": len(part),
        "field exact match (%)": round(100 * part["fields_correct"].sum() / part["fields_scored"].sum(), 2),
        "assertion pass rate (%)": round(100 * part["all_online_assertions"].mean(), 2),
        "p50_ms": round(float(np.percentile(part["latency_ms"], 50)), 1),
        "p95_ms": round(float(np.percentile(part["latency_ms"], 95)), 1),
        "p99_ms": round(float(np.percentile(part["latency_ms"], 99)), 1),
    } if len(part) else None


clean, drifted, switched = scores[~scores["drifted"]], scores[scores["drifted"] & ~scores["switched"]], scores[scores["switched"]]
passed = clean["all_online_assertions"].tolist()
windows = [sum(passed[i - 120:i]) / 120 for i in range(120, len(passed) + 1)]  # 2 min at 1 card/s
result = {"clean": stats(clean), "drifted": stats(drifted), "switched": stats(switched), "errors": errors, "clean_2m_pass_rate_min": round(min(windows), 3)}
json.dump(result, open(f"{path}_scores.json", "w"), indent=2)
print(json.dumps(result, indent=2))