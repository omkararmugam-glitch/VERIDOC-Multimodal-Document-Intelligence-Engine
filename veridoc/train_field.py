"""Train and evaluate a local field classifier on template-disjoint synthetic documents."""
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .core import ROOT, ocr, profile
from .field_model import FieldModel, candidate, features

KEYS = ["invoice id", "date", "total", "other"]
TEMPLATES = {
    "train": [
        ("Invoice ID", "Invoice Date", "Total", "Page"),
        ("Invoice Number", "Issue Date", "Grand Total", "Reference"),
        ("Invoice No", "Billing Date", "Amount Due", "Batch"),
        ("Bill ID", "Date Issued", "Total Amount", "Department"),
    ],
    "calibration": [
        ("Invoice Ref", "Date of Issue", "Balance Due", "Copy"),
        ("Bill Number", "Billing Day", "Total Due", "Account"),
    ],
    "test": [
        ("Invoice Code", "Invoice Issued Date", "Final Total", "Order"),
        ("Billing ID", "Document Date", "Amount Payable", "Sheet"),
        ("Invoice Reference", "Issue Day", "Total Payable", "Customer"),
    ],
}


def generate(directory):
    rng = random.Random(20261226)
    rows = []
    manifest = []
    for split, templates in TEMPLATES.items():
        for index, labels in enumerate(templates):
            for sample in range(8 if split == "train" else 4):
                values = [f"VD-{rng.randrange(10000, 99999)}",
                          f"2026-{rng.randrange(1, 13):02}-{rng.randrange(1, 29):02}",
                          f"{rng.randrange(30, 2000)}.{rng.randrange(100):02}", str(rng.randrange(1, 99))]
                pairs = list(zip(KEYS, labels, values))
                rng.shuffle(pairs)
                image = Image.new("RGB", (900, 320), "white")
                draw = ImageDraw.Draw(image)
                font = ImageFont.truetype("arial.ttf", 32)
                for line, (key, label, value) in enumerate(pairs):
                    text = f"{label}: {value}"
                    draw.text((30 + 12 * index, 25 + line * 67), text, font=font, fill="black")
                    if split != "test":
                        rows.append((split, key, label, value))
                name = f"{split}-{index}-{sample}.png"
                path = directory / name
                image.save(path)
                manifest.append({"path": name, "split": split, "template": f"{split}-{index}",
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                 "fields": [{"key": key, "label": label, "value": value} for key, label, value in pairs]})
    (directory / "manifest.json").write_text(json.dumps({"seed": 20261226, "provenance": "Original synthetic invoice templates",
        "records": manifest}, indent=2), encoding="utf-8")
    return rows, manifest


def train(output):
    started = time.perf_counter()
    directory = ROOT / "datasets" / "field-model-v1"
    directory.mkdir(parents=True, exist_ok=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, manifest = generate(directory)
    training = [row for row in rows if row[0] == "train"]
    calibration = [row for row in rows if row[0] == "calibration"]
    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform([features(label, value) for _, _, label, value in training])
    classifier = LogisticRegression(max_iter=300, random_state=2026)
    classifier.fit(matrix, [key for _, key, _, _ in training])
    logits = classifier.decision_function(vectorizer.transform([features(label, value) for _, _, label, value in calibration]))
    targets = np.array([list(classifier.classes_).index(key) for _, key, _, _ in calibration])

    def loss(temperature):
        probabilities = softmax(logits / temperature, axis=1)
        return float(-np.log(probabilities[np.arange(len(targets)), targets].clip(1e-12)).mean())

    temperature = float(minimize_scalar(loss, bounds=(0.2, 10), method="bounded").x)
    probabilities = softmax(logits / temperature, axis=1)
    # Choose a threshold using calibration only, requiring at least 90% accepted-label accuracy.
    threshold = 1.0
    for option in np.linspace(0.25, 0.95, 71):
        accepted = probabilities.max(axis=1) >= option
        if accepted.any() and (probabilities.argmax(axis=1)[accepted] == targets[accepted]).mean() >= 0.90:
            threshold = float(option)
            break
    artifact = {"version": 1, "classes": classifier.classes_.tolist(), "vocabulary": vectorizer.vocabulary_,
                "weights": classifier.coef_.tolist(), "intercept": classifier.intercept_.tolist(),
                "temperature": temperature, "threshold": threshold}
    model_path = output / "field-model-v1.json"
    model_path.write_text(json.dumps(artifact), encoding="utf-8")
    model = FieldModel.load(model_path)
    training_s = time.perf_counter() - started
    evaluation_started = time.perf_counter()
    predictions = []
    counts = {"tp": 0, "fp": 0, "fn": 0, "baseline_tp": 0, "baseline_fp": 0, "baseline_fn": 0}
    aliases = {label.lower(): key for _, key, label, _ in training}
    confidence_pairs = []
    for record in manifest:
        if record["split"] != "test":
            continue
        with Image.open(directory / record["path"]) as image:
            lines = ocr(image, profile("laptop")["timeout"])
        fields, review = model.extract({"page": 1, "lines": lines})
        truth = {(field["key"], field["value"]) for field in record["fields"] if field["key"] != "other"}
        predicted = {(field["key"], field["value"]) for field in fields}
        baseline = set()
        for line in lines:
            parsed = candidate(line["text"])
            if parsed:
                label, value = parsed
                key = aliases.get(label.lower())
                if key and key != "other":
                    baseline.add((key, value))
                predicted_key, confidence = model.predict(label, value)
                expected = next((field["key"] for field in record["fields"] if field["value"] == value), None)
                confidence_pairs.append((confidence, int(predicted_key == expected)))
        for prefix, observed in [("", predicted), ("baseline_", baseline)]:
            counts[prefix + "tp"] += len(observed & truth)
            counts[prefix + "fp"] += len(observed - truth)
            counts[prefix + "fn"] += len(truth - observed)
        predictions.append({"path": record["path"], "fields": fields, "review": review, "ocr": lines,
                            "truth": record["fields"], "baseline": sorted(baseline)})
    def metrics(prefix):
        tp, fp, fn = (counts[prefix + name] for name in ("tp", "fp", "fn"))
        return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                "f1": 2 * tp / max(1, 2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn}
    ece = 0.0
    for lo in np.arange(0, 1, 0.1):
        bucket = [(c, y) for c, y in confidence_pairs if lo <= c < lo + 0.1 or (lo > 0.89 and c == 1)]
        if bucket:
            ece += len(bucket) / len(confidence_pairs) * abs(np.mean([c for c, _ in bucket]) - np.mean([y for _, y in bucket]))
    report = {"model": metrics(""), "alias_baseline": metrics("baseline_"), "train_candidates": len(training),
              "calibration_candidates": len(calibration), "test_documents": len(predictions),
              "test_candidates": len(confidence_pairs), "test_ece": float(ece), "temperature": temperature,
              "threshold": threshold, "training_seconds": training_s, "evaluation_seconds": time.perf_counter() - evaluation_started,
              "predictions": predictions}
    (output / "field-model-evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {key: value for key, value in report.items() if key != "predictions"}
