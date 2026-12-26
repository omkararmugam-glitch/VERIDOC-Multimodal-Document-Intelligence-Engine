"""Bounded document rendering, OCR, and evidence-based extraction."""
import json
import math
import os
import re
import subprocess
import tempfile
from datetime import date
from decimal import Decimal

from .layout import skew_angle, reading_order, scanned_grid, chart_marks
from .tamper import indicators
from .security import bounded_file
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage
import pymupdf

PACKAGE = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE.parent
ROOT = SOURCE_ROOT if (SOURCE_ROOT / "configs/profiles.json").is_file() else Path.cwd()


def profile(name):
    path = ROOT / "configs/profiles.json"
    if not path.is_file():
        path = PACKAGE / "profiles.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))[name]


def quality(image):
    sample = image.convert("L")
    sample.thumbnail((1200, 1200))
    gray = np.asarray(sample, dtype=np.float32)
    return {"contrast": float(np.std(gray)),
            "blur_score": float(np.var(ndimage.laplace(gray))),
            "noise_score": float(np.median(np.abs(gray - ndimage.median_filter(gray, size=3)))),
            "skew_correction_degrees": skew_angle(sample),
            "foreground_fraction": float(np.mean(gray < 180))}


def preprocess(image, mode):
    if mode == "raw":
        return image
    gray = image.convert("L")
    scores = quality(gray)
    if mode == "fixed" or scores["noise_score"] > 2:
        gray = gray.filter(ImageFilter.MedianFilter(3))
    if mode == "fixed" or scores["contrast"] < 45:
        gray = ImageOps.autocontrast(gray, cutoff=1)
    if mode == "fixed":
        gray = gray.point(lambda p: 255 if p > 155 else 0)
    elif scores["blur_score"] < 100:
        gray = gray.filter(ImageFilter.UnsharpMask(radius=2, percent=130, threshold=3))
    return gray.convert("RGB")


def ocr(image, limit, language=None, backend="windows"):
    if backend == "rapid":
        from .rapid_ocr import recognize
        return recognize(image)
    if backend == "handwriting":
        from .handwriting import recognize_page
        return recognize_page(image)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "page.png"
        recognizer_image = image.convert("RGB")
        recognizer_image.thumbnail((2500,2500))
        recognizer_image.save(path)
        script = (PACKAGE / "windows_ocr.ps1").read_text(encoding="utf-8-sig")
        # The recognizer runs in a child process using a trusted, fixed command.
        command = "& { " + script + "\n} -ImagePath $env:VERIDOC_OCR_IMAGE"
        env = dict(os.environ, VERIDOC_OCR_IMAGE=str(path), VERIDOC_OCR_LANGUAGE=language or "")
        powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        result = subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-Command", command],
                                env=env, capture_output=True, encoding="utf-8",
                                timeout=limit, check=True)
        lines = json.loads(result.stdout)
        if recognizer_image.size != image.size:
            sx,sy = image.width/recognizer_image.width,image.height/recognizer_image.height
            for line in lines:
                line["bbox"] = [round(value*(sx if index%2==0 else sy),2)
                                for index,value in enumerate(line["bbox"])]
        return lines


def pages(path, limits):
    path = bounded_file(path, limits["max_bytes"])
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as doc:
            if doc.needs_pass or len(doc) > limits["max_pages"]:
                raise ValueError("Encrypted PDF or page limit exceeded")
            for page in doc:
                rect = page.rect
                area = rect.width * rect.height
                if not math.isfinite(area) or area <= 0:
                    raise ValueError("Invalid PDF page dimensions")
                scale = min(limits["dpi"] / 72, (limits["max_pixels"] / area) ** 0.5)
                matrix = pymupdf.Matrix(scale, scale)
                raster = (rect * matrix).irect
                if raster.width * raster.height > limits["max_pixels"]:
                    scale *= 0.99 * math.sqrt(limits["max_pixels"] / (raster.width * raster.height))
                    matrix = pymupdf.Matrix(scale, scale)
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                if pix.width * pix.height > limits["max_pixels"]:
                    raise ValueError("Rendered page exceeds pixel limit")
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                lines = []
                text_chars = 0
                flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
                for block in page.get_text("dict", sort=True, flags=flags)["blocks"]:
                    for line in block.get("lines", []):
                        text = "".join(span["text"] for span in line["spans"])
                        if text.strip():
                            text_chars += len(text)
                            if len(lines) >= limits.get("max_lines_per_page",10000) or text_chars > limits.get("max_text_chars_per_page",1000000):
                                raise ValueError("Native text exceeds page limit")
                            box=pymupdf.Rect(line["bbox"])*page.rotation_matrix*matrix
                            lines.append({"text": text, "bbox":[round(box.x0-pix.x,2),round(box.y0-pix.y,2),
                                                                round(box.x1-pix.x,2),round(box.y1-pix.y,2)]})
                yield image, lines
    elif path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        with Image.open(path) as source:
            if getattr(source, "n_frames", 1) > limits["max_pages"]:
                raise ValueError("Image page limit exceeded")
            for index in range(getattr(source, "n_frames", 1)):
                source.seek(index)
                if source.width * source.height > limits["max_pixels"]:
                    raise ValueError("Image pixel limit exceeded")
                yield ImageOps.exif_transpose(source).convert("RGB"), []
    else:
        raise ValueError("Unsupported document format")


def recognize_page(image, native, limits, mode, force_ocr, language, backend="windows"):
    if native and not force_ocr:
        return native, "native", 0.0
    angle = 0.0
    original_width, original_height = image.size
    if mode == "orient":
        # Compare four cardinal views; keep the original on a tie.
        best = None
        for rotation in (0,90,180,270):
            view = image.rotate(rotation, expand=True, fillcolor="white")
            recognized = ocr(view, limits["timeout"], language, backend)
            text = " ".join(line["text"] for line in recognized)
            structured = sum(bool(re.match(r"^[A-Za-z][A-Za-z /#.-]{1,50}:\s*\S",line["text"])) for line in recognized)
            words = len(re.findall(r"[A-Za-z]{3,}",text))
            score = structured*10 + words
            if best is None or score>best[0]:
                best = (score,rotation,view,recognized)
        _,angle,image,lines = best
    elif mode == "auto":
        angle = skew_angle(image)
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor="white")
        mode = "raw"
    if mode != "orient":
        lines = ocr(preprocess(image, mode), limits["timeout"], language, backend)
    if angle:
        radians = np.deg2rad(angle)
        cosine, sine = np.cos(radians), np.sin(radians)
        cx, cy = image.width / 2, image.height / 2
        for line in lines:
            x0, y0, x1, y1 = line["bbox"]
            points = [(original_width/2 + cosine*(x-cx) - sine*(y-cy),
                       original_height/2 + sine*(x-cx) + cosine*(y-cy)) for x in (x0,x1) for y in (y0,y1)]
            line["bbox"] = [round(max(0, min(x for x,y in points)), 2),
                            round(max(0, min(y for x,y in points)), 2),
                            round(min(original_width, max(x for x,y in points)), 2),
                            round(min(original_height, max(y for x,y in points)), 2)]
    return lines, {"rapid":"rapid_ocr","handwriting":"trocr"}.get(backend,"windows_ocr"), angle


def process(path, limits, mode="adaptive", force_ocr=False, field_model=None, language=None, analyze=False, fuse=False, document_model=None, ocr_backend="windows"):
    if fuse and field_model is None:
        raise ValueError("Fusion requires a trained field model")
    result = {"source": str(path), "pages": [], "fields": [], "review": []}
    for number, (image, native) in enumerate(pages(path, limits), 1):
        lines, method, angle = recognize_page(image, native, limits, mode, force_ocr, language, ocr_backend)
        if len(lines) > limits.get("max_lines_per_page",10000) or sum(len(line["text"]) for line in lines)>limits.get("max_text_chars_per_page",1000000):
            raise ValueError("OCR text exceeds page limit")
        if mode == "orient" and angle:
            columns = 1
        else:
            lines, columns = reading_order(lines, image.width)
        page = {"page": number, "width": image.width, "height": image.height,
                "quality": quality(image), "method": method, "deskew_degrees": angle,
                "columns": columns, "complexity": "complex" if columns > 1 or len(lines) > 35 else "simple",
                "lines": lines}
        if analyze:
            page["tables"] = scanned_grid(image, lines)
            page["chart_marks"] = chart_marks(image)
            page["tampering_indicators"] = indicators(image)
        result["pages"].append(page)
        if field_model is not None:
            if fuse:
                secondary_mode = "adaptive" if mode in {"raw", "auto"} else "raw"
                secondary_lines, secondary_method, _ = recognize_page(image, [], limits, secondary_mode, True, language, ocr_backend)
                page["secondary_lines"] = secondary_lines
                page["secondary_method"] = secondary_method
            continue
        for line in lines:
            match = re.match(r"^([\w][\w /-]{1,40}):\s*(\S.*?)\s*$", line["text"])
            if match:
                key, value = match.groups()
                result["fields"].append({"key": key.lower(), "value": value, "page": number,
                                         "bbox": line["bbox"], "evidence": line["text"],
                                         "confidence": None})
    domain = None
    result["classification"] = classify(result)
    if document_model is not None:
        prediction = document_model.predict(result)
        result["classification"] = prediction["label"]
        result["classification_prediction"] = prediction
        if not prediction["abstained"]:
            domain = prediction["label"]
    if field_model is not None:
        for page in result["pages"]:
            fields, review = field_model.extract(page, domain)
            if fuse:
                from .fusion import agreement
                secondary_page = {**page, "lines": page["secondary_lines"], "method": page["secondary_method"]}
                second_fields, second_review = field_model.extract(secondary_page, domain)
                fields, review = agreement(fields, review, second_fields, second_review)
            result["fields"].extend(fields)
            result["review"].extend(review)
    result["review"].extend(validate(result))
    return result


def classify(document):
    text = " ".join(line["text"].lower() for page in document["pages"] for line in page["lines"])
    if "invoice" in text:
        return "invoice"
    if "abstract" in text and "references" in text:
        return "research_paper"
    if "balance sheet" in text or "financial report" in text:
        return "financial_report"
    return "unknown"


def validate(document):
    issues = []
    seen = {}
    for field in document["fields"]:
        page = next((p for p in document["pages"] if p["page"] == field["page"]), None)
        if page is None or not any(line["bbox"] == field["bbox"] and field["value"] in line["text"] and
                                  field["evidence"] == line["text"] for line in page["lines"] + page.get("secondary_lines", [])):
            issues.append({"key": field["key"], "reason": "unsupported_evidence"})
        if field["key"] in seen and seen[field["key"]] != field["value"]:
            issues.append({"key": field["key"], "reason": "conflicting_values"})
        seen[field["key"]] = field["value"]
        if "total" in field["key"] and not re.fullmatch(r"[$€£]?\s*[\d,]+(?:\.\d{2})?", field["value"]):
            issues.append({"key": field["key"], "reason": "invalid_amount"})
        if field["key"] == "date" or field["key"].endswith(" date"):
            try:
                date.fromisoformat(field["value"])
            except ValueError:
                issues.append({"key": field["key"], "reason": "invalid_iso_date"})
    amounts = {}
    for key in ("subtotal", "tax", "total"):
        values = {f["value"] for f in document["fields"] if f["key"] == key}
        if len(values) == 1:
            value = values.pop().replace(",", "").strip("$€£ ")
            if re.fullmatch(r"\d+(?:\.\d{2})?", value):
                amounts[key] = Decimal(value)
    if len(amounts) == 3 and amounts["subtotal"] + amounts["tax"] != amounts["total"]:
        issues.append({"key": "total", "reason": "arithmetic_mismatch"})
    return issues


def ask(document, question):
    question_lower = question.lower()
    tokens = set(re.findall(r"\w+", question_lower)) - {"what", "is", "the", "of", "a", "in", "please"}
    pages = document.get("pages", [])
    if "summarize" in tokens or "summary" in tokens:
        terms = {"abstract", "findings", "results", "conclusion", "summary"}
        evidence = [{"page": page["page"], **line} for page in pages for line in page["lines"]
                    if set(re.findall(r"\w+", line["text"].lower())) & terms]
        if evidence:
            return {"answer": " ".join(item["text"] for item in evidence[:5]),
                    "evidence": evidence[:5], "method": "extractive_summary"}
        return {"answer": None, "reason": "No explicit summary or findings evidence"}
    if tokens & {"tallest", "shortest"} and tokens & {"bar", "mark", "bars", "marks"}:
        chart_pages = [page for page in pages if page.get("chart_marks")]
        if len(chart_pages) != 1:
            return {"answer": None, "reason": "Exactly one analyzed chart page is required"}
        page = chart_pages[0]
        marks = page["chart_marks"]
        function = max if "tallest" in tokens else min
        extreme = function(mark["height_pixels"] for mark in marks)
        indices = [i for i,mark in enumerate(marks) if mark["height_pixels"] == extreme]
        if len(indices) != 1:
            return {"answer": None, "reason": "Multiple marks share the requested height"}
        index = indices[0]
        return {"answer": str(index+1), "method": "left_to_right_mark_index",
                "evidence": [{"page":page["page"], **marks[index]}]}
    if "sum" in tokens and ("pages" in tokens or "across" in tokens):
        matched=[field for field in document["fields"] if set(field["key"].split())<=tokens]
        if not matched or len({field["key"] for field in matched})!=1:
            return {"answer":None,"reason":"Specify one numeric field to sum across pages"}
        if len({field["page"] for field in matched})!=len(matched):
            return {"answer":None,"reason":"Multiple values for a field on one page"}
        amounts=[]
        for field in matched:
            issues=validate({"pages":pages,"fields":[field]})
            value=field["value"].replace(",","").strip()
            if issues or not re.fullmatch(r"\d+(?:\.\d+)?",value):
                return {"answer":None,"reason":"Unsupported or non-numeric field"}
            amounts.append(Decimal(value))
        return {"answer":format(sum(amounts),"f"),"method":"cross_page_sum","evidence":matched}
    candidates = []
    for field in document["fields"]:
        overlap = tokens & set(field["key"].split())
        if overlap:
            candidates.append((len(overlap), field))
    if not candidates:
        return {"answer": None, "reason": "No supported field found"}
    best = max(score for score, _ in candidates)
    matched = [field for score, field in candidates if score == best]
    if len({field["value"] for field in matched}) != 1:
        return {"answer": None, "reason": "Ambiguous evidence", "evidence": matched}
    if not pages:
        return {"answer":None,"reason":"No source pages available for verification"}
    if pages:
        issues = validate({"pages":pages,"fields":matched})
        if issues:
            return {"answer":None,"reason":"Field failed evidence or format validation","issues":issues}
    return {"answer": matched[0]["value"], "evidence": matched}
