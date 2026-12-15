import json
import numpy as np

# these numbers are from scripts/B2/confidence_calibration_check.ipynb
THRESHOLD = 0.54
CARDS = 30

# loads data results from results/T2_drift_detection since that is what we are comparing against
def load(name):
    rows = sorted((json.loads(l) for l in open(f"results/T2_drift_detection/{name}.jsonl")), key=lambda r: r["sent_at"])
    drift_time = json.load(open(f"results/T2_drift_detection/{name}_summary.json"))["drift_time"]
    t = np.array([r["sent_at"] for r in rows])
    conf = np.array([np.mean([d["conf"] for d in r["detections"]]) if r["detections"] else 0 for r in rows])
    return t, conf, drift_time

# finds when an alarm would have fired 
# (compares against last one so doesnt fire every single time < threshold. this is how grafana behaves)
def alarms(t, conf):
    mean = np.convolve(conf, np.ones(CARDS) / CARDS, "valid")
    below = mean < THRESHOLD
    return t[CARDS - 1:][below & ~np.roll(below, 1)]

# get the detection delay
t, conf, drift_time = load("10_clean_10_degrade")
first = [f for f in alarms(t, conf) if f >= drift_time][0]

# how many alarms would have fired from the clean run
t_clean, conf_clean, _ = load("clean_run")

print("B2 Experiment: confidence")
print("Threshold: ", THRESHOLD)
print("Cards: ", CARDS)
print("Detection delay", round(first - drift_time, 1), "s")
print("false alarms in clean run", len(alarms(t_clean, conf_clean)))