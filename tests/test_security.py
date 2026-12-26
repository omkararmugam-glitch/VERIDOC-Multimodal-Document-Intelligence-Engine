"""Regression tests for security fixes at CLI and artifact boundaries."""
import csv
import json
import sys

import pymupdf
import pytest
from PIL import Image

from veridoc.cli import save
from veridoc.core import ask, pages, process, profile
from veridoc.field_model import FieldModel
from veridoc.security import bounded_file, contained_path, load_document, spreadsheet_text
from veridoc.worker import run_guarded


@pytest.mark.parametrize("value",["=1+1"," +1","-5","@SUM(1,2)","\tformula","\nformula","＝1+1"])
def test_spreadsheet_formula_inert(value):
    assert spreadsheet_text(value)=="'"+value


def test_export_preserves_raw_json_without_injecting_markup(tmp_path):
    payload="=1+1"
    text="Value: =1+1\n```\n![remote](https://example.invalid/pixel)"
    doc={"pages":[{"page":1,"lines":[{"text":text,"bbox":[0,0,10,10]}]}],
         "fields":[{"key":"value","value":payload,"page":1,"bbox":[0,0,10,10],"evidence":text,"confidence":None}]}
    save(doc,tmp_path,"document")
    assert json.loads((tmp_path/"document.json").read_text())["fields"][0]["value"]==payload
    with (tmp_path/"document.csv").open(newline="",encoding="utf-8") as handle:
        assert next(csv.DictReader(handle))["value"]=="'=1+1"
    markdown=(tmp_path/"document.md").read_text()
    assert "````text\n" in markdown and markdown.endswith("````")


def test_artifact_path_traversal(tmp_path):
    with pytest.raises(ValueError,match="escapes"):
        contained_path(tmp_path,"../outside.json")
    with pytest.raises(ValueError,match="Absolute"):
        contained_path(tmp_path,tmp_path/"absolute.json")


def test_file_bytes_limit(tmp_path):
    file=tmp_path/"data.txt"
    file.write_text("123456")
    with pytest.raises(ValueError,match="size limit"):
        bounded_file(file,5)


def test_invalid_json_document_shape(tmp_path):
    file=tmp_path/"doc.json"
    file.write_text('{"fields":[],"pages":[{"page":1,"lines":[{"text":"x","bbox":[1,2,0,4]}]}]}')
    with pytest.raises(ValueError,match="Invalid page"):
        load_document(file)


def test_invalid_model_vocabulary(tmp_path):
    file=tmp_path/"model.json"
    file.write_text(json.dumps({"classes":["other","total"],"vocabulary":{"token":999},
                                "weights":[[0],[1]],"intercept":[0,0],"temperature":1,"threshold":0.5}))
    with pytest.raises(ValueError,match="vocabulary"):
        FieldModel.load(file)


def test_qa_requires_source_pages():
    assert ask({"fields":[{"key":"total","value":"99.00"}]},"What is the total?")["answer"] is None


def test_encrypted_pdf_is_rejected(tmp_path):
    path=tmp_path/"encrypted.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path,encryption=pymupdf.PDF_ENCRYPT_AES_256,user_pw="pass",owner_pw="owner")
    with pytest.raises(ValueError,match="Encrypted"):
        list(pages(path,profile("smoke")))


def test_rotated_pdf_coordinates(tmp_path):
    path=tmp_path/"rotated.pdf"
    with pymupdf.open() as pdf:
        page=pdf.new_page(width=200,height=400)
        page.insert_text((30,70),"Total: 123.45")
        page.set_rotation(90)
        pdf.save(path)
    result=process(path,profile("smoke"))
    page=result["pages"][0]
    assert result["fields"][0]["value"]=="123.45"
    x0,y0,x1,y1=result["fields"][0]["bbox"]
    assert 0<=x0<x1<=page["width"] and 0<=y0<y1<=page["height"]


def test_worker_timeout():
    assert run_guarded([sys.executable,"-c","import time; time.sleep(4)"],0.25,256*2**20)==124


def test_worker_memory_budget():
    assert run_guarded([sys.executable,"-c","import time; x=bytearray(40*1024*1024); time.sleep(4)"],4,16*2**20)==125


def test_profile_package_matches_source():
    from veridoc.core import PACKAGE, ROOT
    assert json.loads((PACKAGE/"profiles.json").read_text())==json.loads((ROOT/"configs/profiles.json").read_text())
