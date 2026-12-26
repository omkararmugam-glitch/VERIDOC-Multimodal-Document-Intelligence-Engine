"""Small independently generated document-type and perception audit."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .core import ROOT, process, profile
from .layout import chart_marks
from .tamper import indicators


def run(output):
    directory = ROOT/"datasets"/"perception-v1"
    directory.mkdir(parents=True,exist_ok=True)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    specs = [("invoice",["Invoice 2134","Date: 2026-10-14","Total: 83.00"]),
             ("research_paper",["Research article","Abstract: Results are preliminary","References: Study A"]),
             ("financial_report",["Financial report","Assets: 4000","Liabilities: 500"]),
             ("unknown",["Assembly instructions","Step 1: Remove cover","Step 2: Check parts"]),
             ("invoice",["Billing statement","Amount Due: 33.00","Billing ID: VD-341"]),
             ("research_paper",["Technical research note","Methods: Sampling","Findings: Positive result"]),
             ("financial_report",["Balance sheet","Assets: 3000","Equity: 2000"]),
             ("unknown",["Contact details","Name: Lee","Office: 4"])]
    font = ImageFont.truetype("arial.ttf",32)
    records = []
    predictions = []
    for i,(truth,texts) in enumerate(specs):
        image = Image.new("RGB",(850,280),"white")
        draw = ImageDraw.Draw(image)
        for row,text in enumerate(texts):
            draw.text((25+5*i,25+row*70),text,font=font,fill="black")
        path=directory/f"class-{i}.png"
        image.save(path)
        records.append({"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"class":truth})
        doc=process(path,profile("smoke"),mode="raw")
        predictions.append({"truth":truth,"prediction":doc["classification"],"path":path.name})
    chart_rows=[]
    for i,heights in enumerate(([40,95,140],[120,60,180],[75,150,50])):
        chart=Image.new("RGB",(420,300),"white")
        draw=ImageDraw.Draw(chart)
        for x,h,color in zip((70,170,270),heights,("blue","red","green")):
            draw.rectangle((x,250-h+1,x+45,250),fill=color)
        path=directory/f"chart-{i}.png"
        chart.save(path)
        records.append({"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"heights":heights})
        marks=chart_marks(chart)
        chart_rows.append({"truth":list(heights),"prediction":[m["height_pixels"] for m in marks]})
    rng=np.random.default_rng(2026)
    tamper_rows=[]
    for i in range(4):
        clean=np.clip(180+rng.normal(0,14,(320,320)),0,255).astype("uint8")
        altered=clean.copy()
        altered[96:128,96:128]=rng.integers(0,256,(32,32),dtype=np.uint8)
        for kind,pixels in [("clean",clean),("altered",altered)]:
            image=Image.fromarray(pixels)
            path=directory/f"texture-{i}-{kind}.png"
            image.save(path)
            records.append({"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"condition":kind})
            found=indicators(image)
            tamper_rows.append({"condition":kind,"flagged":bool(found),"indicators":found})
    results={"classification_accuracy":sum(p["truth"]==p["prediction"] for p in predictions)/len(predictions),
             "classification_predictions":predictions,"chart_exact_height_count":sum(row["truth"]==row["prediction"] for row in chart_rows),
             "chart_total":len(chart_rows),"chart_rows":chart_rows,
             "texture_clean_flagged":sum(r["flagged"] for r in tamper_rows if r["condition"]=="clean"),
             "texture_altered_flagged":sum(r["flagged"] for r in tamper_rows if r["condition"]=="altered"),"texture_rows":tamper_rows}
    (directory/"manifest.json").write_text(json.dumps({"provenance":"Original synthetic perception fixtures","seed":2026,"records":records},indent=2),encoding="utf-8")
    (output/"perception-audit.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    return {k:v for k,v in results.items() if k not in {"classification_predictions","chart_rows","texture_rows"}}
