"""Deterministic synthetic OCR baseline and matched preprocessing experiment."""
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from .core import ROOT, ocr, preprocess, profile


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j-1] + (x != y)))
        row = next_row
    return row[-1]


def benchmark(name, output):
    limits = profile(name)
    directory = ROOT / "datasets" / "veridoc-bench-v1" / name
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    rng = np.random.default_rng(2026)
    for index in range(limits["samples"]):
        condition = ["clean", "blur", "noise", "low_contrast"][index % 4]
        text = f"Invoice ID: VD{index:04d}\nTotal: {100 + index * 7}.50"
        image = Image.new("RGB", (900, 240), "white")
        font = ImageFont.truetype("arial.ttf", 38)
        ImageDraw.Draw(image).multiline_text((30, 35), text, font=font, fill="black", spacing=15)
        if condition == "blur":
            image = image.filter(ImageFilter.GaussianBlur(2.5))
        elif condition == "noise":
            data = np.asarray(image, dtype=float)
            image = Image.fromarray(np.clip(data + rng.normal(0, 35, data.shape), 0, 255).astype("uint8"))
        elif condition == "low_contrast":
            image = image.point(lambda x: 110 + x * 0.22)
        path = directory / f"{index:03}.png"
        image.save(path)
        records.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "truth": text, "condition": condition, "split": "test", "template": "invoice-v1"})
    manifest = {"version": "1", "provenance": "VERIDOC synthetic generated images",
                "license": "original synthetic benchmark; no external document data", "seed": 2026, "records": records}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    for record in records:
        with Image.open(directory / record["path"]) as image:
            for experiment, mode in [("E0", "raw"), ("E1", "fixed"), ("E2", "adaptive")]:
                start = time.perf_counter()
                lines = ocr(preprocess(image, mode), limits["timeout"])
                elapsed = time.perf_counter() - start
                observed = " ".join(" ".join(line["text"].split()) for line in lines)
                truth = " ".join(record["truth"].split())
                rows.append({"sample": record["path"], "condition": record["condition"], "experiment": experiment,
                             "text": observed, "cer": distance(truth, observed) / len(truth),
                             "wer": distance(truth.split(), observed.split()) / len(truth.split()),
                             "latency_s": elapsed})
    summary = {}
    for experiment in ["E0", "E1", "E2"]:
        matches = [row for row in rows if row["experiment"] == experiment]
        summary[experiment] = {metric: statistics.mean(row[metric] for row in matches)
                               for metric in ["cer", "wer", "latency_s"]}
    rng_bootstrap = random.Random(2026)
    differences = [next(r["cer"] for r in rows if r["sample"] == record["path"] and r["experiment"] == "E2") -
                   next(r["cer"] for r in rows if r["sample"] == record["path"] and r["experiment"] == "E0")
                   for record in records]
    boot = sorted(statistics.mean(rng_bootstrap.choices(differences, k=len(differences))) for _ in range(2000))
    result = {"profile": name, "samples": len(records), "backend": "Windows OCR",
              "summary": summary, "paired_cer_delta_e2_minus_e0": statistics.mean(differences),
              "bootstrap_95_ci": [boot[50], boot[1949]], "rows": rows}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"benchmark-{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
