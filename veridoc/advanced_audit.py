"""Annotation-based receipt evidence, table topology and controlled tamper audit."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .core import ROOT,process,profile
from .external_experiment import receipt_rows,normalized_amount
from .tamper import indicators
from .benchmark import distance


def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/max(1,union)


def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    directory=ROOT/"datasets"/"advanced-audit-v1"
    directory.mkdir(parents=True,exist_ok=True)
    external=json.loads((ROOT/"results/external-rapid-experiment.json").read_text())
    by_id={row["id"]:row for row in external["cord"]["records"]}
    evidence=[]
    tamper=[]
    rng=np.random.default_rng(2026)
    manifests=[]
    for ident,image,total,truth in receipt_rows("test",12):
        row=by_id[ident]
        annotation=[]
        for line in truth["valid_line"]:
            if line["category"]!="total.total_price":
                continue
            for word in line["words"]:
                if normalized_amount(word["text"])!=normalized_amount(total):
                    continue
                q=word["quad"]
                annotation.append([min(q[f"x{i}"] for i in range(1,5)),min(q[f"y{i}"] for i in range(1,5)),
                                   max(q[f"x{i}"] for i in range(1,5)),max(q[f"y{i}"] for i in range(1,5))])
        selected=row["ranked"] if row["ranked"] and row["ranked"]["confidence"]>=external["cord"]["threshold"] else row["visual_evidence"]
        accepted=row["predictions"]["E8"] is not None
        overlap=max([iou(selected["bbox"],target) for target in annotation],default=0) if accepted and selected else 0
        evidence.append({"id":ident,"accepted":accepted,"correct":row["predictions"]["E8"]==row["gold"],
                         "annotated_amount_boxes":annotation,"iou":overlap})
        gray=np.asarray(image.convert("L")).copy()
        y,x=gray.shape[0]//2,gray.shape[1]//2
        changed=gray.copy()
        changed[y-20:y+20,x-20:x+20]=rng.integers(0,256,(40,40),dtype=np.uint8)
        for condition,im in [("original",image),("injected",Image.fromarray(changed).convert("RGB"))]:
            alerts=indicators(im)
            tamper.append({"id":ident,"condition":condition,"flagged":bool(alerts),"alerts":alerts})
    tables=[]
    font=ImageFont.truetype("arial.ttf",29)
    for size in (2,3,4):
        image=Image.new("RGB",(700,700),"white")
        draw=ImageDraw.Draw(image)
        positions=[int(50+i*600/size) for i in range(size+1)]
        for point in positions:
            draw.line((point,50,point,650),fill="black",width=3)
            draw.line((50,point,650,point),fill="black",width=3)
        truth=[]
        for r in range(size):
            row=[]
            for c in range(size):
                text=f"{r+1}{c+1}"
                draw.text((positions[c]+25,positions[r]+30),text,font=font,fill="black")
                row.append(text)
            truth.append(row)
        path=directory/f"grid-{size}.png"
        image.save(path)
        manifests.append({"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"truth":truth})
        doc=process(path,profile("smoke"),mode="raw",analyze=True,ocr_backend="rapid")
        grids=doc["pages"][0]["tables"]
        predicted=grids[0]["cells"] if grids else []
        exact=sum(r<len(predicted) and c<len(predicted[r]) and predicted[r][c]==truth[r][c] for r in range(size) for c in range(size))
        tables.append({"size":size,"truth":truth,"prediction":predicted,"correct_cells":exact,"target_cells":size*size,
                       "topology_exact":len(predicted)==size and all(len(row)==size for row in predicted)})
    multilingual=[]
    for language,text in [("Indonesian","Jumlah pembayaran: 15000"),("Spanish","TOTAL factura: 25,50"),("French","Montant total: 32,40")]:
        image=Image.new("RGB",(850,150),"white")
        ImageDraw.Draw(image).text((30,45),text,font=font,fill="black")
        path=directory/(language.lower()+".png")
        image.save(path)
        manifests.append({"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"truth":text})
        doc=process(path,profile("smoke"),mode="raw",ocr_backend="rapid")
        observed=" ".join(l["text"] for l in doc["pages"][0]["lines"])
        multilingual.append({"language":language,"truth":text,"prediction":observed,"cer":distance(text,observed)/len(text)})
    records=external["cord"]["records"]
    paired=np.array([[int(r["predictions"]["E3"]==r["gold"]),int(r["predictions"]["E8"]==r["gold"])] for r in records])
    boot=paired[rng.integers(len(paired),size=(5000,len(paired)))].mean(axis=1)
    report={"evidence":{"accepted":sum(r["accepted"] for r in evidence),
                         "iou_at_least_half":sum(r["accepted"] and r["iou"]>=0.5 for r in evidence),
                         "mean_iou_accepted":float(np.mean([r["iou"] for r in evidence if r["accepted"]])),
                         "rows":evidence},
            "tamper":{"original_flagged":sum(r["flagged"] for r in tamper if r["condition"]=="original"),
                      "injected_flagged":sum(r["flagged"] for r in tamper if r["condition"]=="injected"),
                      "samples_per_condition":12,"rows":tamper},
            "tables":{"topology_exact":sum(r["topology_exact"] for r in tables),"samples":len(tables),
                      "cell_exact_accuracy":sum(r["correct_cells"] for r in tables)/sum(r["target_cells"] for r in tables),"rows":tables},
            "multilingual":{"mean_cer":float(np.mean([r["cer"] for r in multilingual])),"rows":multilingual},
            "paired_e8_minus_e3_accuracy_95_ci":np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist()}
    (directory/"manifest.json").write_text(json.dumps({"provenance":"Original synthetic table and multilingual fixtures","records":manifests},indent=2),encoding="utf-8")
    (output/"advanced-audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {key:({k:v for k,v in value.items() if k!="rows"} if isinstance(value,dict) else value) for key,value in report.items()}
