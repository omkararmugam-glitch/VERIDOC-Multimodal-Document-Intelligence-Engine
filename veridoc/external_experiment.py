"""CORD receipt total recognition, VLM fusion, and matched ablations."""
import io
import json
import re
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import psutil
from PIL import Image
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer

from .core import ROOT,ocr,preprocess,profile,pages
from .vision import VisionModel


def normalized_amount(value):
    return re.sub(r"\D","",str(value)).lstrip("0") or "0" if value is not None and re.search(r"\d",str(value)) else None


def receipt_rows(split,count):
    path=next((ROOT/"datasets/cord-v2-external/data").glob(f"{split}-*.parquet"))
    seen=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
        row=batch.to_pylist()[0]
        truth=json.loads(row["ground_truth"])
        total=truth.get("gt_parse",{}).get("total",{}).get("total_price")
        if not isinstance(total,str):
            continue
        with Image.open(io.BytesIO(row["image"]["bytes"])) as source:
            image=source.convert("RGB")
        yield truth["meta"]["image_id"],image,total,truth
        seen+=1
        if seen>=count:
            break


def candidates(lines,width,height):
    rows=[]
    for line in lines:
        text=line["text"]
        lower=text.lower()
        bbox=line["bbox"]
        row_context=" ".join(other["text"].lower() for other in lines if
                             abs((other["bbox"][1]+other["bbox"][3]-bbox[1]-bbox[3])/2)<max(8,(bbox[3]-bbox[1])*0.65))
        for match in re.finditer(r"(?<![A-Za-z0-9])\d[\d.,]*\d(?![A-Za-z0-9])",text):
            value=normalized_amount(match.group())
            if not value:
                continue
            features={"total":float("total" in lower),"row_total":float("total" in row_context),
                      "subtotal":float("sub" in row_context and "total" in row_context),
                      "cash":float(any(word in row_context for word in ("cash","change","bayar","tunai","kembali"))),
                      "tax":float(any(word in row_context for word in ("tax","ppn","discount","disc"))),
                      "end":float(not text[match.end():].strip()),"digits":min(len(value),10)/10,
                      "y":bbox[3]/height,"right":bbox[2]/width,
                      "amount_format":float(bool(re.search(r"[,.]\d{3}$",match.group())))}
            rows.append({"value":value,"text":text,"bbox":bbox,"features":features,"raw":match.group()})
    return rows


def basic(rows):
    eligible=[row for row in rows if row["features"]["total"] and not row["features"]["subtotal"]]
    return max(eligible,key=lambda row:(row["features"]["end"],row["features"]["y"])) if eligible else None


class ReceiptModel:
    def __init__(self,artifact):
        self.vocabulary=artifact["vocabulary"]
        self.weights=np.asarray(artifact["weights"])
        self.intercept=artifact["intercept"]
        self.threshold=artifact["threshold"]
        self.backend=artifact.get("backend","windows")

    def rank(self,rows):
        if not rows:
            return None
        scored=[]
        for row in rows:
            value=self.intercept+sum(self.weights[self.vocabulary[key]]*value for key,value in row["features"].items()
                                     if key in self.vocabulary)
            scored.append({**row,"confidence":float(expit(value))})
        return max(scored,key=lambda row:row["confidence"])


def detect(image,mode,backend="windows"):
    start=time.perf_counter()
    lines=ocr(preprocess(image,mode),profile("laptop")["timeout"],backend=backend)
    return candidates(lines,image.width,image.height),time.perf_counter()-start


def vision_amount(proposal):
    matches=re.findall(r"\d[\d.,]*",proposal)
    return normalized_amount(matches[0]) if len(matches)==1 else None


def run(output,backend="windows"):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    training=[]
    labels=[]
    calibration=[]
    for index,(ident,image,total,_) in enumerate(receipt_rows("validation",24)):
        rows,_=detect(image,"raw",backend)
        gold=normalized_amount(total)
        if index<16:
            training.extend(row["features"] for row in rows)
            labels.extend(int(row["value"]==gold) for row in rows)
        else:
            calibration.append((rows,gold))
    vectorizer=DictVectorizer()
    classifier=LogisticRegression(max_iter=300,class_weight="balanced",random_state=2026)
    classifier.fit(vectorizer.fit_transform(training),labels)
    artifact={"vocabulary":vectorizer.vocabulary_,"weights":classifier.coef_[0].tolist(),
              "intercept":float(classifier.intercept_[0]),"threshold":0.5,"backend":backend}
    ranker=ReceiptModel(artifact)
    calibration_rows=[(ranker.rank(rows),gold) for rows,gold in calibration]
    threshold=1.0
    for option in np.linspace(0.3,0.99,70):
        accepted=[(row,gold) for row,gold in calibration_rows if row and row["confidence"]>=option]
        if accepted and sum(row["value"]==gold for row,gold in accepted)/len(accepted)>=0.8:
            threshold=float(option)
            break
    artifact["threshold"]=threshold
    ranker=ReceiptModel(artifact)
    (ROOT/"models"/("receipt-total-rapid-v1.json" if backend=="rapid" else "receipt-total-v1.json")).write_text(json.dumps(artifact,indent=2),encoding="utf-8")
    model=VisionModel(ROOT/"models/pretrained/smolvlm-256m")
    records=[]
    methods=defaultdict(list)
    for ident,image,total,truth in receipt_rows("test",12):
        gold=normalized_amount(total)
        modes={mode:detect(image,mode,backend) for mode in ("raw","fixed","adaptive")}
        raw,raw_time=modes["raw"]
        rank=ranker.rank(raw)
        visual=model.propose(image,"What is the final total amount on this receipt? Answer only the number.",max_tokens=16)
        proposed=vision_amount(visual["proposal"])
        supported=next((row for row in raw if row["value"]==proposed),None)
        def val(row):
            return row["value"] if row else None
        confident=rank and rank["confidence"]>=threshold
        observations={"E0":(val(basic(raw)),raw_time),"E1":(val(basic(modes["fixed"][0])),modes["fixed"][1]),
                      "E2":(val(basic(modes["adaptive"][0])),modes["adaptive"][1]),
                      "E3":(val(rank),raw_time),"E4":(proposed,visual["seconds"]),
                      "E5":(proposed if proposed and val(rank)==proposed else None,raw_time+visual["seconds"]),
                      "E6":(proposed if supported else None,raw_time+visual["seconds"]),
                      "E7":(val(rank) if confident else proposed,raw_time+(0 if confident else visual["seconds"])),
                      "E8":(val(rank) if confident else proposed if supported else None,raw_time+(0 if confident else visual["seconds"]))}
        for experiment,(value,latency) in observations.items():
            methods[experiment].append({"correct":value==gold,"accepted":value is not None,"seconds":latency,
                                       "unsupported":value is not None and not any(row["value"]==value for row in raw)})
        records.append({"id":ident,"gold":gold,"raw_gold":total,"ranked":rank,"visual":visual,
                        "visual_evidence":supported,"predictions":{name:value for name,(value,_) in observations.items()},
                        "review":observations["E8"][0] is None})
        print(f"CORD test {ident} complete",flush=True)
    summary={}
    for experiment,rows in methods.items():
        accepted=sum(row["accepted"] for row in rows)
        correct=sum(row["correct"] for row in rows)
        summary[experiment]={"exact_match":correct/len(rows),"coverage":accepted/len(rows),
                             "accepted_accuracy":correct/max(1,accepted),"unsupported_rate":sum(row["unsupported"] for row in rows)/max(1,accepted),
                             "mean_component_seconds":sum(row["seconds"] for row in rows)/len(rows)}
    chart=[]
    path=next((ROOT/"datasets/chartqa-external/data").glob("test-*.parquet"))
    for index,batch in enumerate(pq.ParquetFile(path).iter_batches(batch_size=1)):
        if index>=6:
            break
        row=batch.to_pylist()[0]
        with Image.open(io.BytesIO(row["image"]["bytes"])) as source:
            image=source.convert("RGB")
        result=model.propose(image,row["query"]+" Answer only the answer.",max_tokens=24)
        predicted=result["proposal"].strip().lower()
        exact=any(predicted==str(label).strip().lower() for label in row["label"])
        relaxed=exact
        for label in row["label"]:
            try:
                target=float(label)
                relaxed=relaxed or abs(float(predicted)-target)<=0.05*abs(target)
            except (ValueError,TypeError):
                pass
        chart.append({"index":index,"query":row["query"],"gold":row["label"],"prediction":result["proposal"],
                      "exact":exact,"within_5_percent":relaxed,"seconds":result["seconds"]})
    report={"ocr_backend":backend,"cord":{"train_receipts":16,"calibration_receipts":len(calibration),"test_receipts":len(records),
                    "candidate_count":len(training),"threshold":threshold,"summary":summary,
                    "records":records,"latency_note":"Components measured once and summed per policy; excludes one-time model load."},
            "chartqa":{"samples":len(chart),"exact_accuracy":sum(r["exact"] for r in chart)/len(chart),
                       "relaxed_accuracy":sum(r["within_5_percent"] for r in chart)/len(chart),"rows":chart},
            "rss_mib":psutil.Process().memory_info().rss/2**20}
    (output/("external-rapid-experiment.json" if backend=="rapid" else "external-experiment.json")).write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {"cord":summary,"chartqa":{k:v for k,v in report["chartqa"].items() if k!="rows"},"rss_mib":report["rss_mib"]}


def extract_receipt(path, model_path, checkpoint=None, profile_name="laptop"):
    ranker=ReceiptModel(json.loads(Path(model_path).read_text(encoding="utf-8")))
    visual=None
    result=[]
    for number,(image,_) in enumerate(pages(path,profile(profile_name)),1):
        rows,elapsed=detect(image,"raw",ranker.backend)
        best=ranker.rank(rows)
        proposal=None
        accepted=best if best and best["confidence"]>=ranker.threshold else None
        route="ocr"
        if accepted is None and checkpoint:
            if visual is None:
                visual=VisionModel(checkpoint)
            proposal=visual.propose(image,"What is the final total amount on this receipt? Answer only the number.",max_tokens=16)
            amount=vision_amount(proposal["proposal"])
            accepted=next((row for row in rows if row["value"]==amount),None)
            route="vlm_evidence"
        result.append({"page":number,"total":accepted["raw"] if accepted else None,
                       "normalized":accepted["value"] if accepted else None,
                       "evidence":{key:accepted[key] for key in ("text","bbox")} if accepted else None,
                       "review":accepted is None,"route":route,"visual_proposal":proposal,
                       "ocr_seconds":elapsed})
    return result
