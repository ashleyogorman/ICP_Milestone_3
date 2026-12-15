import argparse
import io
import json
import os
import shutil
import time
import urllib.request
from multiprocessing import Pool

os.environ["OMP_THREAD_LIMIT"] = "1"

import cv2
import numpy as np
import pandas as pd
from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image

from icp.assertions import ASSERTION_NAMES, check_card, normalize
from icp.degrade import LEVELS, degrade
from icp.fields import FIELD_CLASSES, assign_fields, assign_fields_from_labels
from icp.ocr import build_ocr
from icp.preprocess import preprocess, unrotate_boxes

# Alex
FAST_MODEL = "https://github.com/tesseract-ocr/tessdata_fast/raw/main/chi_sim.traineddata"
MODEL_DIR = "models/t1_fast"
OUT_DIR = "results/t1"
CONFIGS = {
    "deployed": {
        "variant": "tesseract-fast-runs",
        "enhancement": "deskew",
        "channel": "green-blue",
        "ocr": {"psm": 11, "tessdata": "fast", "split": "digit runs and single characters"},
    },
    "alternative": {
        "variant": "tesseract-fast-runs-corrected",
        "enhancement": "flatten-denoise",
        "channel": "green-blue",
        "ocr": {"psm": 11, "tessdata": "fast", "split": "digit runs and single characters", "address_correction": "addresses.txt"},
    },
    "improved": {
        "variant": "tesseract-fast-runs-corrected",
        "enhancement": "flatten",
        "channel": "green-blue",
        "ocr": {"psm": 11, "tessdata": "fast", "split": "digit runs and single characters", "address_correction": "addresses.txt"},
    },
}
COLORS = {"field exact match": "#0072B2", "assertion pass rate": "#E69F00", "field rule pass rate": "#009E73"}
FIELD_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#000000", "#999999"]
OCR = {}


def prepare_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    model = os.path.join(MODEL_DIR, "chi_sim.traineddata")
    if not os.path.exists(model):
        urllib.request.urlretrieve(FAST_MODEL, model)
    shutil.copy("registry/addresses.txt", os.path.join(MODEL_DIR, "addresses.txt"))


def init():
    cv2.setNumThreads(1)
    for name, config in CONFIGS.items():
        OCR[name] = build_ocr("tesseract", config["ocr"], MODEL_DIR)


def run_card(job):
    name, level, card, png = job
    config = CONFIGS[name]
    image = np.array(Image.open(io.BytesIO(degrade(png, level))).convert("RGB"))
    start = time.perf_counter()
    x, transform = preprocess(image, config["enhancement"], config["channel"])
    detections = OCR[name](x)
    latency = time.perf_counter() - start
    if transform is not None:
        detections = unrotate_boxes(detections, transform)
    return {"config": name, "level": level, "card": card, "latency": latency, "result": detections}


def run_sweep(ds, cards, cache_path, workers):
    done = set()
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                done.add((row["config"], row["level"], row["card"]))
    images = {}
    for name in CONFIGS:
        for level in LEVELS:
            todo = [c for c in cards if (name, level, c) not in done]
            print(f"{name} {level}: {len(todo)} of {len(cards)} cards to run", flush=True)
            if not todo:
                continue
            for c in todo:
                if c not in images:
                    images[c] = ds[c]["image"]["bytes"]
            jobs = [(name, level, c, images[c]) for c in todo]
            with Pool(workers, initializer=init) as pool, open(cache_path, "a", encoding="utf-8") as f:
                for row in pool.imap_unordered(run_card, jobs, chunksize=4):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")


def score(ds, cards, cache_path) -> pd.DataFrame:
    labels = dict(zip(cards, ds.select(cards)["ocr"]))
    rows = []
    with open(cache_path, encoding="utf-8") as f:
        for line in f:
            run = json.loads(line)
            if run["card"] not in labels or run["config"] not in CONFIGS:
                continue
            target = labels[run["card"]]
            fields = assign_fields_from_labels(run["result"], target)
            row = {"config": run["config"], "level": run["level"], "card": run["card"], "latency": run["latency"]}
            for t in target:
                truth = normalize(t["word"])
                if truth:
                    row[f"{FIELD_CLASSES[t['cls']]}_correct"] = fields[FIELD_CLASSES[t["cls"]]] == truth
            labeled = check_card(fields)
            online = check_card(assign_fields(run["result"]))
            row.update({a: v for a, v in labeled.items()})
            row.update({f"rule {a}": v for a, v in online.items()})
            row["all_assertions"] = all(labeled.values())
            row["field_rule"] = all(online.values())
            rows.append(row)
    scores = pd.DataFrame(rows).drop_duplicates(["config", "level", "card"], keep="last")
    return scores[scores["card"].isin(cards)]


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    correct = [f"{name}_correct" for name in FIELD_CLASSES]
    grouped = scores.groupby(["config", "level"], sort=False)
    table = pd.DataFrame({
        "cards": grouped.size(),
        "field exact match (%)": 100 * grouped[correct].sum().sum(axis=1) / grouped[correct].count().sum(axis=1),
        **{f"{name} (%)": 100 * grouped[f"{name}_correct"].mean() for name in FIELD_CLASSES},
        "assertion pass rate (%)": 100 * grouped["all_assertions"].mean(),
        **{f"{a} {ASSERTION_NAMES[a]} (%)": 100 * grouped[a].mean() for a in ASSERTION_NAMES},
        "field rule pass rate (%)": 100 * grouped["field_rule"].mean(),
        **{f"field rule {a} (%)": 100 * grouped[f"rule {a}"].mean() for a in ASSERTION_NAMES},
        "rule agrees with assertions (%)": 100 * (scores["all_assertions"] == scores["field_rule"]).groupby([scores["config"], scores["level"]], sort=False).mean(),
        "mean latency (s)": grouped["latency"].mean(),
        "p95 latency (s)": grouped["latency"].quantile(0.95),
    }).reset_index()
    table["config"] = pd.Categorical(table["config"], list(CONFIGS))
    table["level"] = pd.Categorical(table["level"], LEVELS)
    return table.sort_values(["config", "level"]).reset_index(drop=True)


def drops(table: pd.DataFrame) -> pd.DataFrame:
    measures = ["field exact match (%)", "assertion pass rate (%)", "field rule pass rate (%)"] + [f"{n} (%)" for n in FIELD_CLASSES]
    rows = []
    for name, part in table.groupby("config", sort=False, observed=True):
        base = part[part["level"] == "L0"].iloc[0]
        for _, r in part.iterrows():
            rows.append({"config": name, "level": r["level"], **{m.replace(" (%)", " drop (pts)"): base[m] - r[m] for m in measures}})
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, drop_table: pd.DataFrame, slice_name: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = list(range(len(LEVELS)))
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(5.2 * len(CONFIGS), 3.8), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), CONFIGS):
        part = drop_table[drop_table["config"] == name]
        for measure, color in COLORS.items():
            ax.plot(levels, part[f"{measure} drop (pts)"], color=color, linewidth=2, marker="o", markersize=5, label=measure)
        ax.set_title(f"{name}: {CONFIGS[name]['variant']}\n{CONFIGS[name]['enhancement']} + {CONFIGS[name]['channel']}", fontsize=10)
        ax.set_xticks(levels, LEVELS)
        ax.set_xlabel("drift level")
        ax.grid(axis="y", color="#dddddd", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("drop from L0 (percentage points)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{slice_name}_drops.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(5.2 * len(CONFIGS), 3.8), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), CONFIGS):
        part = table[table["config"] == name]
        for field, color in zip(FIELD_CLASSES, FIELD_COLORS):
            ax.plot(levels, part[f"{field} (%)"], color=color, linewidth=2, marker="o", markersize=5, label=field)
        ax.set_title(f"{name}: {CONFIGS[name]['variant']}", fontsize=10)
        ax.set_xticks(levels, LEVELS)
        ax.set_xlabel("drift level")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#dddddd", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("field exact match (%)")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{slice_name}_fields.png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice", default="test", choices=["dev", "test"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--out", default="results/t1")
    args = parser.parse_args()
    global OUT_DIR
    OUT_DIR = args.out
    os.makedirs(OUT_DIR, exist_ok=True)
    prepare_models()
    splits = json.load(open("results/splits/splits.json"))
    ds = load_dataset(splits["dataset"], split="train", revision=splits["revision"]).cast_column("image", HFImage(decode=False))
    cards = splits[args.slice]
    cache_path = os.path.join(OUT_DIR, f"{args.slice}_runs.jsonl")

    if not args.score_only:
        run_sweep(ds, cards, cache_path, args.workers)

    scores = score(ds, cards, cache_path)
    table = summarize(scores)
    drop_table = drops(table)
    table.round(2).to_csv(os.path.join(OUT_DIR, f"{args.slice}_summary.csv"), index=False)
    drop_table.round(2).to_csv(os.path.join(OUT_DIR, f"{args.slice}_drops.csv"), index=False)
    plot(table, drop_table, args.slice)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(table.round(2).to_string(index=False))
        print(drop_table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
