"""Cardinal rotation correction pilot with matched OCR input."""
import hashlib
import json
import time
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from .core import ROOT,process,profile
from .benchmark import distance


def run(output):
    directory=ROOT/"datasets"/"orientation-v1"
    directory.mkdir(parents=True,exist_ok=True)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    truth=["Invoice Number: IN-02345","Billing Date: 2026-12-27","Total Amount: 315.50"]
    records=[]
    rows=[]
    for rotation in (0,90,180,270):
        image=Image.new("RGB",(900,350),"white")
        draw=ImageDraw.Draw(image)
        font=ImageFont.truetype("arial.ttf",36)
        for row,text in enumerate(truth):
            draw.text((45,45+row*85),text,font=font,fill="black")
        image=image.rotate(rotation,expand=True,fillcolor="white")
        path=directory/f"rotation-{rotation}.png"
        image.save(path)
        records.append({"path":path.name,"rotation":rotation,"truth":truth,
                        "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
        for mode in ("raw","orient"):
            start=time.perf_counter()
            doc=process(path,profile("smoke"),mode=mode)
            page=doc["pages"][0]
            observed=" ".join(line["text"] for line in page["lines"])
            rows.append({"rotation":rotation,"mode":mode,"correction":page["deskew_degrees"],
                         "cer":distance(" ".join(truth),observed)/len(" ".join(truth)),
                         "latency":time.perf_counter()-start,"observed":observed})
    summary={mode:{"mean_cer":sum(row["cer"] for row in rows if row["mode"]==mode)/4,
                   "mean_latency":sum(row["latency"] for row in rows if row["mode"]==mode)/4}
             for mode in ("raw","orient")}
    summary["correct_orientation"]=sum((row["rotation"]+row["correction"])%360==0 for row in rows if row["mode"]=="orient")
    (directory/"manifest.json").write_text(json.dumps({"provenance":"Original synthetic rotated invoice","records":records},indent=2),encoding="utf-8")
    (output/"orientation-experiment.json").write_text(json.dumps({"summary":summary,"rows":rows},indent=2),encoding="utf-8")
    return summary
