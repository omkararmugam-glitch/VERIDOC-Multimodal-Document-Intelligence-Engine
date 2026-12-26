"""Bounds and integrity helpers for untrusted document and artifact inputs."""
import hashlib
import json
import math
from pathlib import Path


def bounded_file(path, max_bytes):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    if path.stat().st_size > max_bytes:
        raise ValueError("File exceeds profile size limit")
    return path


def load_json(path, max_bytes=32_000_000):
    path = bounded_file(path, max_bytes)
    def invalid_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=invalid_constant)


def contained_path(root, relative):
    root = Path(root).resolve()
    relative = Path(relative)
    if relative.is_absolute() or relative.drive:
        raise ValueError("Absolute artifact path is not permitted")
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError("Artifact path escapes its declared root")
    return candidate


def verify_manifest(root, manifest_name="manifest.json"):
    root = Path(root)
    manifest = load_json(contained_path(root, manifest_name))
    for record in manifest["records"]:
        path = contained_path(root, record["path"])
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != record["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {record['path']}")
    return manifest


def spreadsheet_text(value):
    """Keep untrusted spreadsheet cells inert; JSON retains the original."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if value.startswith(("\t", "\r", "\n")) or stripped.startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")):
        return "'" + value
    return value


def load_document(path):
    document = load_json(path, max_bytes=64_000_000)
    if not isinstance(document, dict) or not isinstance(document.get("pages"), list) or not isinstance(document.get("fields"), list):
        raise ValueError("Document JSON must contain pages and fields arrays")
    def valid_line(line):
        box = line.get("bbox") if isinstance(line, dict) else None
        return (isinstance(line, dict) and isinstance(line.get("text"), str)
                and isinstance(box, list) and len(box) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box)
                and box[0] <= box[2] and box[1] <= box[3])
    page_ids = set()
    for page in document["pages"]:
        if (not isinstance(page, dict) or type(page.get("page")) is not int or page["page"] < 1
                or page["page"] in page_ids or not isinstance(page.get("lines"), list)
                or not all(valid_line(line) for line in page["lines"])):
            raise ValueError("Invalid page or source line in document JSON")
        page_ids.add(page["page"])
        if not isinstance(page.get("secondary_lines", []), list) or not all(valid_line(line) for line in page.get("secondary_lines", [])):
            raise ValueError("Invalid secondary source line")
    for field in document["fields"]:
        if (not isinstance(field, dict) or not isinstance(field.get("key"), str)
                or not isinstance(field.get("value"), str) or not isinstance(field.get("evidence"), str)
                or type(field.get("page")) is not int or not valid_line({"text":field.get("evidence"),"bbox":field.get("bbox")})):
            raise ValueError("Invalid extracted field in document JSON")
    if not isinstance(document.get("review", []), list) or not all(isinstance(item, dict) for item in document.get("review", [])):
        raise ValueError("Invalid review queue in document JSON")
    return document

def validate_linear_artifact(artifact):
    """Check exported classifier shape and calibration before inference."""
    import numpy as np
    if not isinstance(artifact,dict):
        raise ValueError("Model artifact must be a JSON object")
    classes=artifact.get("classes")
    vocabulary=artifact.get("vocabulary")
    if (not isinstance(classes,list) or not 2<=len(classes)<=256
            or not all(isinstance(key,str) and key for key in classes) or len(set(classes))!=len(classes)):
        raise ValueError("Invalid model classes")
    if (not isinstance(vocabulary,dict) or not 1<=len(vocabulary)<=100000
            or not all(isinstance(key,str) and type(index) is int for key,index in vocabulary.items())
            or set(vocabulary.values())!=set(range(len(vocabulary)))):
        raise ValueError("Invalid model vocabulary indices")
    weights=np.asarray(artifact.get("weights"),dtype=float)
    intercept=np.asarray(artifact.get("intercept"),dtype=float)
    if weights.shape!=(len(classes),len(vocabulary)) or intercept.shape!=(len(classes),):
        raise ValueError("Invalid model weight dimensions")
    if not np.isfinite(weights).all() or not np.isfinite(intercept).all():
        raise ValueError("Non-finite model weights")
    for name in ("temperature","domain_temperature"):
        if name in artifact or name=="temperature":
            value=artifact.get(name)
            if not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError("Invalid model temperature")
    for name in ("threshold","domain_threshold"):
        if name in artifact or name=="threshold":
            value=artifact.get(name)
            if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
                raise ValueError("Invalid model threshold")
    domains=artifact.get("domain_keys",{})
    if not isinstance(domains,dict) or any(not isinstance(keys,list) or not keys or not set(keys)<=set(classes) for keys in domains.values()):
        raise ValueError("Invalid model domain schema")
