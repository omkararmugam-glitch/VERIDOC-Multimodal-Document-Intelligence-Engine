import json
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from veridoc.core import ask, pages, process, profile, validate
from veridoc.benchmark import distance


def test_pdf_cross_page_evidence(tmp_path):
    path = tmp_path / "invoice.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 70), "Invoice ID: VD123")
        page = pdf.new_page()
        page.insert_text((50, 70), "Total: 123.45")
        pdf.save(path)
    result = process(path, profile("smoke"))
    assert result["classification"] == "invoice"
    assert ask(result, "What is the total?")["answer"] == "123.45"
    assert result["fields"][1]["page"] == 2
    assert not validate(result)
    result["fields"][1]["value"] = "900.00"
    assert validate(result)[0]["reason"] == "unsupported_evidence"


def test_limits(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (100, 100)).save(path)
    limits = dict(profile("smoke"), max_pixels=10)
    with pytest.raises(ValueError, match="pixel limit"):
        list(pages(path, limits))


def test_ocr_real_image():
    path = Path("results/ocr_probe.png")
    doc = process(path, profile("smoke"))
    assert doc["fields"][0]["value"] == "123.45"
    assert doc["pages"][0]["method"] == "windows_ocr"


def test_distance():
    assert distance("abc", "axc") == 1
    assert distance(["a", "b"], ["a"]) == 1


def test_abstain():
    assert ask({"fields": []}, "What is the total?")["answer"] is None


def test_trained_model_review():
    from veridoc.field_model import FieldModel

    model = FieldModel.load("models/field-model-v1.json")
    doc = process("datasets/field-model-v1/test-2-0.png", profile("smoke"),
                  mode="raw", field_model=model)
    assert len(doc["fields"]) == 2
    assert not validate(doc)
    assert doc["review"][0]["reason"] == "uncertain_model_prediction"
    assert doc["review"][0]["key"] == "invoice id"
    assert doc["review"][0]["confidence"] < model.threshold
    assert ask(doc, "What is the total?")["answer"] == "1060.41"

def test_multidomain_inference():
    from veridoc.document_model import DocumentModel
    from veridoc.field_model import FieldModel
    doc=process("datasets/multidomain-v1/form-4-0.png",profile("smoke"),mode="raw",
                field_model=FieldModel.load("models/field-model-domain-v2.json"),
                document_model=DocumentModel.load("models/document-model-v1.json"))
    assert doc["classification"]=="form"
    assert {field["key"] for field in doc["fields"]}=={"name","email","phone"}
    assert not validate(doc)

def test_cross_page_sum(tmp_path):
    path=tmp_path/"expenses.pdf"
    with pymupdf.open() as pdf:
        for value in ("12.50","20.25"):
            page=pdf.new_page()
            page.insert_text((30,50),f"Total: {value}")
        pdf.save(path)
    doc=process(path,profile("smoke"))
    answer=ask(doc,"What is the sum of total across pages?")
    assert answer["answer"]=="32.75"
    assert {item["page"] for item in answer["evidence"]}=={1,2}
