from pathlib import Path
import json

import pytest
from PIL import Image, ImageDraw, ImageFont

from veridoc.core import process, profile, validate
from veridoc.layout import reading_order, scanned_grid, chart_marks, skew_angle
from veridoc.review import resolve


def test_layout_order():
    lines = [{"text": f"{side}{row}", "bbox": [x, 30+row*30, x+60, 50+row*30]}
             for row in range(3) for side,x in [("L",20),("R",230)]]
    ordered, columns = reading_order(lines, 400)
    assert columns == 2
    assert [line["text"] for line in ordered] == ["L0","L1","L2","R0","R1","R2"]


def test_grid_and_chart():
    image = Image.new("RGB", (300,300),"white")
    draw = ImageDraw.Draw(image)
    for point in (30,150,270):
        draw.line((point,30,point,270), fill="black", width=3)
        draw.line((30,point,270,point), fill="black", width=3)
    lines = [{"text":"A","bbox":[50,50,70,70]}, {"text":"B","bbox":[170,50,190,70]},
             {"text":"C","bbox":[50,170,70,190]}, {"text":"D","bbox":[170,170,190,190]}]
    assert scanned_grid(image,lines)[0]["cells"] == [["A","B"],["C","D"]]
    chart = Image.new("RGB",(300,300),"white")
    draw = ImageDraw.Draw(chart)
    draw.rectangle((40,150,80,250), fill="blue")
    draw.rectangle((120,50,160,250), fill="red")
    assert [mark["height_pixels"] for mark in chart_marks(chart)] == [101,201]


def test_deskew():
    image = Image.new("RGB",(800,300),"white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("arial.ttf",32)
    for y in (40,110,180):
        draw.text((30,y),"Document baseline text",font=font,fill="black")
    tilted = image.rotate(8,fillcolor="white")
    assert abs(skew_angle(tilted)+8) <= 2


def test_review_correction():
    document = json.loads(Path("results/test-2-0.json").read_text())
    resolved = resolve(document,0,"accept")
    assert len(resolved["fields"]) == 3
    assert not resolved["review"]
    assert not validate(resolved)
    assert len(document["fields"]) == 2
    with pytest.raises(ValueError,match="evidence"):
        resolve(document,0,"accept",value="invented")


def test_native_table(tmp_path):
    import pymupdf
    pdf_path = tmp_path/"table.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300,height=300)
        for x in (30,150,270):
            page.draw_line((x,30),(x,270))
            page.draw_line((30,x),(270,x))
        for x,y,text in [(50,60,"A"),(170,60,"B"),(50,180,"C"),(170,180,"D")]:
            page.insert_text((x,y),text)
        pdf.save(pdf_path)
    result = process(pdf_path, profile("smoke"), analyze=True)
    assert result["pages"][0]["tables"][0]["cells"] == [["A","B"],["C","D"]]


def test_date_and_arithmetic():
    lines = [{"text": f"{key}: {value}", "bbox": [0,i*20,100,i*20+15]}
             for i,(key,value) in enumerate([("date","2026-02-30"),("subtotal","10.00"),("tax","2.00"),("total","15.00")])]
    fields = [{"key": line["text"].split(": ")[0], "value": line["text"].split(": ")[1],
               "page":1,"bbox":line["bbox"],"evidence":line["text"]} for line in lines]
    issues = validate({"pages":[{"page":1,"lines":lines}],"fields":fields})
    assert {issue["reason"] for issue in issues} == {"invalid_iso_date","arithmetic_mismatch"}


def test_fusion_disagreement():
    from veridoc.fusion import agreement
    first = {"key":"total","value":"10.00","confidence":0.9}
    second = {"key":"total","value":"12.00","confidence":0.95}
    accepted, review = agreement([first],[],[second],[])
    assert not accepted
    assert {item["reason"] for item in review} == {"recognizer_disagreement","secondary_only_evidence"}
    accepted, review = agreement([first],[],[first],[])
    assert accepted == [first] and not review

def test_digit_abstention():
    from veridoc.digits import recognize
    prediction = recognize("datasets/digits-local-v1/sample.png", "models/handwritten-digit-v1.json")
    assert prediction["review"] and prediction["digit"] is None


def test_vision_requires_local_weights(tmp_path):
    from veridoc.vision import understand
    with pytest.raises(ValueError,match="local Transformers"):
        understand("results/ocr_probe.png",tmp_path,"Read the total")

def test_summary_and_chart_question():
    from veridoc.core import ask
    doc = {"fields":[], "pages":[{"page":1,"lines":[{"text":"Findings: Material improved.","bbox":[1,2,3,4]}],
                                 "chart_marks":[{"bbox":[1,2,3,4],"height_pixels":6},
                                                {"bbox":[5,6,7,8],"height_pixels":12}]}]}
    assert ask(doc,"Summarize the findings")["answer"] == "Findings: Material improved."
    assert ask(doc,"Which bar is tallest?")["answer"] == "2"


def test_qa_rejects_mutated_evidence():
    from veridoc.core import ask
    doc = {"pages":[{"page":1,"lines":[{"text":"Total: 12.00","bbox":[1,2,3,4]}]}],
           "fields":[{"key":"total","value":"99.00","page":1,"bbox":[1,2,3,4],"evidence":"Total: 12.00"}]}
    assert ask(doc,"What is the total?")["answer"] is None

def test_cardinal_orientation():
    doc=process("datasets/orientation-v1/rotation-90.png",profile("smoke"),mode="orient")
    page=doc["pages"][0]
    assert page["deskew_degrees"]==270
    assert any(field["value"]=="315.50" for field in doc["fields"])
    for line in page["lines"]:
        x0,y0,x1,y1=line["bbox"]
        assert 0<=x0<=x1<=page["width"] and 0<=y0<=y1<=page["height"]
