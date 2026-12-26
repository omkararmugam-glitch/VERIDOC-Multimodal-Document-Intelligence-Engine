"""Matched local layout, evidence, routing, and review experiments."""
import copy
import hashlib
import json
import time
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from .core import ROOT, process, profile, validate
from .layout import reading_order, skew_angle
from .benchmark import distance
from .field_model import FieldModel


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    directory = ROOT / "datasets" / "geometry-v1"
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    rows = []
    limits = profile("smoke")
    for i in range(6):
        path = directory / f"layout-{i}.pdf"
        expected = [f"Left section {j} item {i}" for j in range(3)] + [f"Right section {j} item {i}" for j in range(3)]
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=600, height=350)
            for j, text in enumerate(expected):
                page.insert_text((40 if j<3 else 335, 60 + j%3*40), text, fontsize=13)
            if i >= 3:
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2,2))
                with pymupdf.open() as scanned:
                    target = scanned.new_page(width=600, height=350)
                    target.insert_image(target.rect, pixmap=pixmap)
                    scanned.save(path)
            else:
                pdf.save(path)
        records.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "truth": expected, "source": "native" if i < 3 else "scanned"})
        for mode, force in [("fixed_ocr", True), ("resource_route", False)]:
            start = time.perf_counter()
            document = process(path, limits, mode="raw", force_ocr=force)
            elapsed = time.perf_counter() - start
            page = document["pages"][0]
            ordered = [line["text"] for line in page["lines"]]
            row_major = [line["text"] for line in sorted(page["lines"], key=lambda l: (round(l["bbox"][1]/10), l["bbox"][0]))]
            rows.append({"document": path.name, "route": mode, "method": page["method"], "seconds": elapsed,
                         "layout_order_error": distance(expected, ordered)/len(expected),
                         "row_order_error": distance(expected, row_major)/len(expected)})
    skew_rows = []
    for angle in [-8,-4,0,4,8]:
        image = Image.new("RGB", (900, 400), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype("arial.ttf", 36)
        truth = ["Invoice ID: VD-12345", "Date: 2026-12-26", "Total: 123.45"]
        for row, text in enumerate(truth):
            draw.text((55, 55+row*80), text, font=font, fill="black")
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor="white")
        path = directory / f"skew-{angle}.png"
        image.save(path)
        records.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "truth": truth, "rotation": angle})
        row = {"rotation": angle, "estimated_correction": skew_angle(image)}
        for mode in ["raw","auto"]:
            result = process(path, limits, mode=mode)
            observed = " ".join(line["text"] for line in result["pages"][0]["lines"])
            reference = " ".join(truth)
            row[mode+"_cer"] = distance(reference, observed)/len(reference)
        skew_rows.append(row)
    model_report = json.loads((ROOT/"models/field-model-evaluation.json").read_text())
    clean = []
    corrupted = []
    review_count = 0
    correct_review = 0
    for record in model_report["predictions"]:
        document = {"pages": [{"page": 1, "lines": record["ocr"]}], "fields": record["fields"]}
        clean.extend(validate(document))
        for field_index in range(len(document["fields"])):
            altered = copy.deepcopy(document)
            altered["fields"][field_index]["value"] += "-INJECTED"
            corrupted.append(any(issue["reason"] == "unsupported_evidence" for issue in validate(altered)))
        target = {(field["key"], field["value"]) for field in record["truth"]}
        review_count += len(record["review"])
        correct_review += sum((field["key"],field["value"]) in target for field in record["review"])
    def mean(items, key):
        return sum(row[key] for row in items)/len(items)
    results = {"E3_layout": {"row_order_error": mean(rows,"row_order_error"),
                             "column_order_error": mean(rows,"layout_order_error")},
               "E6_verification": {"injected": len(corrupted), "detected": sum(corrupted), "clean_issues": len(clean)},
               "E7_routing": {mode: {"mean_seconds": mean([r for r in rows if r["route"]==mode],"seconds"),
                                    "mean_order_error": mean([r for r in rows if r["route"]==mode],"layout_order_error")}
                              for mode in ["fixed_ocr", "resource_route"]},
               "review": {"queued": review_count,"correct_candidates": correct_review,"test_candidates": model_report["test_candidates"]},
               "deskew": {"raw_cer": mean(skew_rows,"raw_cer"),"auto_cer": mean(skew_rows,"auto_cer")}, 
               "rows": rows,"skew_rows":skew_rows}
    (directory/"manifest.json").write_text(json.dumps({"provenance":"Original synthetic geometry documents","records":records},indent=2),encoding="utf-8")
    (output/"geometry-experiments.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    return {k:v for k,v in results.items() if k not in {"rows","skew_rows"}}
