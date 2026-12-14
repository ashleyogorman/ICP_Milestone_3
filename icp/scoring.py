import json
import numpy as np
import pandas as pd
from datasets import load_dataset
from icp.assertions import ASSERTION_NAMES, check_card, normalize
from icp.fields import FIELD_CLASSES, assign_fields_from_labels, assign_fields as assign_fields_label_free

splits = json.load(open("results/splits/splits.json"))
all_labels = load_dataset(splits["dataset"], split="train", revision=splits["revision"]).select_columns(["ocr"])["ocr"]

assertion_names = [f"{a}_{name}" for a, name in ASSERTION_NAMES.items()]

def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def score_fields(fields: dict, target: list[dict]) -> dict:
    scores = {}
    for t in target:
        name = FIELD_CLASSES[t["cls"]]
        truth = normalize(t["word"])
        if not truth:
            continue
        scores[f"{name}_correct"] = fields[name] == truth
        scores[f"{name}_cer"] = edit_distance(fields[name], truth) / len(truth)
    return scores


def required_assertions(fields: dict) -> dict:
    return {f"{a}_{ASSERTION_NAMES[a]}": passed for a, passed in check_card(fields).items()}

    
def score_runs(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        target = all_labels[run["card"]]
        fields = assign_fields_from_labels(run["result"], target)
        scores = score_fields(fields, target)
        assertions = required_assertions(fields)
        correct = [v for k, v in scores.items() if k.endswith("_correct")]
        rows.append({
            "enhancement": run["enhancement"],
            "channel": run["channel"],
            "ocr": run["ocr"],
            "card": run["card"],
            "fields_correct": sum(correct),
            "fields_scored": len(correct),
            "card_exact": all(correct),
            "mean_cer": np.mean([v for k, v in scores.items() if k.endswith("_cer")]),
            "all_assertions": all(assertions.values()),
            "all_online_assertions": all(check_card(assign_fields_label_free(run["result"])).values()),
            **scores,
            **assertions,
        })
    return pd.DataFrame(rows)

def summarize(card_scores: pd.DataFrame) -> pd.DataFrame:
    grouped = card_scores.groupby(["enhancement", "channel", "ocr"], sort=False)
    table = pd.DataFrame({
        "cards": grouped.size(),
        "field exact match (%)": 100 * grouped["fields_correct"].sum() / grouped["fields_scored"].sum(),
        "card exact match (%)": 100 * grouped["card_exact"].mean(),
        "mean CER": grouped["mean_cer"].mean(),
        "assertion pass rate (%)": 100 * grouped["all_assertions"].mean(),
        "online assertion pass rate (%)": 100 * grouped["all_online_assertions"].mean(),
        **{f"{a} (%)": 100 * grouped[a].mean() for a in assertion_names},
    }).round(2).reset_index()
    return table.sort_values("field exact match (%)", ascending=False, ignore_index=True)


def per_field_table(card_scores: pd.DataFrame) -> pd.DataFrame:
    grouped = card_scores.groupby(["enhancement", "channel", "ocr"], sort=False)
    table = pd.DataFrame({f"{name} exact (%)": 100 * grouped[f"{name}_correct"].mean() for name in FIELD_CLASSES})
    for name in FIELD_CLASSES:
        table[f"{name} CER"] = grouped[f"{name}_cer"].mean()
    return table.round(2).reset_index()