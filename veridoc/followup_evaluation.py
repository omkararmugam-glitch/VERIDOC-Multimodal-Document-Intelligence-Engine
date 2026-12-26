"""Independent follow-up evaluation with frozen models and disjoint test images."""
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .core import ROOT
from .external_experiment import ReceiptModel, receipt_rows, normalized_amount, detect, vision_amount
from .rapid_ocr import recognize
from .security import load_json
from .vision import VisionModel


def summarize(rows, key, truth="gold"):
    accepted=[row for row in rows if row[key] is not None]
    correct=sum(row[key]==row[truth] for row in accepted)
    return {"samples":len(rows),"correct":correct,"accepted":len(accepted),
            "exact_match":correct/len(rows),"coverage":len(accepted)/len(rows),
            "accepted_accuracy":correct/len(accepted) if accepted else None}


def run_receipts(output,model):
    previous=load_json(ROOT/"results/external-rapid-experiment.json")
    excluded={row["id"] for row in previous["cord"]["records"]}
    ranker=ReceiptModel(load_json(ROOT/"models/receipt-total-rapid-v1.json"))
    records=[]
    for ident,image,total,truth in receipt_rows("test",100):
        if ident in excluded:
            continue
        gold=normalized_amount(total)
        candidates,ocr_seconds=detect(image,"raw","rapid")
        ranked=ranker.rank(candidates)
        rank_value=ranked["value"] if ranked else None
        confident=ranked is not None and ranked["confidence"]>=ranker.threshold
        proposal=None
        vision_seconds=0.0
        if confident:
            accepted=ranked
        else:
            visual=model.propose(image,"What is the final total amount on this receipt? Answer only the number.",max_tokens=16)
            vision_seconds=visual["seconds"]
            proposal=vision_amount(visual["proposal"])
            matches=[row for row in candidates if row["value"]==proposal]
            accepted=max(matches,key=lambda row:row["features"]["row_total"],default=None)
        evidence=accepted["bbox"] if accepted else None
        records.append({"id":ident,"gold":gold,"ranker":rank_value,"selective_ocr":rank_value if confident else None,
                        "evidence_routed":accepted["value"] if accepted else None,"score":ranked["confidence"] if ranked else None,
                        "visual_proposal":proposal,"evidence":evidence,"ocr_seconds":ocr_seconds,"vision_seconds":vision_seconds})
        if len(records)%10==0:
            print(f"Independent CORD receipts evaluated: {len(records)}",flush=True)
    summary={name:summarize(records,name) for name in ("ranker","selective_ocr","evidence_routed")}
    summary["ranker"]["mean_seconds"]=float(np.mean([row["ocr_seconds"] for row in records]))
    summary["evidence_routed"]["mean_seconds"]=float(np.mean([row["ocr_seconds"]+row["vision_seconds"] for row in records]))
    summary["evidence_routed"]["visual_calls"]=sum(row["vision_seconds"]>0 for row in records)
    paired=np.array([[int(row["ranker"]==row["gold"]),int(row["evidence_routed"]==row["gold"])] for row in records])
    rng=np.random.default_rng(2026)
    boot=paired[rng.integers(len(records),size=(5000,len(records)))].mean(axis=1)
    result={"selection":"All eligible official CORD test receipts excluding the original 12 pilot IDs",
            "excluded_ids":sorted(excluded),"summary":summary,"paired_delta_95_ci":np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist(),
            "rows":records}
    (output/"independent-cord-experiment.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return {k:v for k,v in result.items() if k!="rows"}


def normalize_answer(value):
    value=str(value).strip().lower()
    value=re.sub(r"^(?:the )?answer(?: is|:)?\s+","",value)
    return value.strip(" .\n\"'")


def numeric(value):
    value=normalize_answer(value).replace(",","").rstrip("%")
    try:
        return float(value)
    except ValueError:
        return None


def chart_correct(prediction,targets):
    p=normalize_answer(prediction)
    exact=any(p==normalize_answer(target) for target in targets)
    number=numeric(p)
    for target in targets:
        gold=numeric(target)
        if number is not None and gold is not None and abs(number-gold)<=abs(gold)*.05:
            return exact,True
    return exact,exact


def chart_samples(split,count,excluded=None):
    path=next((ROOT/"datasets/chartqa-external/data").glob(f"{split}-*.parquet"))
    seen=set(excluded or [])
    count_by_kind={0:0,1:0}
    index=-1
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
        index+=1
        row=batch.to_pylist()[0]
        data=row["image"]["bytes"]
        digest=hashlib.sha256(data).hexdigest()
        if split=="test" and index<6:
            seen.add(digest)
            continue
        kind=int(row["human_or_machine"])
        if digest in seen or count_by_kind.get(kind,count)>=count:
            continue
        seen.add(digest)
        count_by_kind[kind]+=1
        with Image.open(io.BytesIO(data)) as source:
            image=source.convert("RGB")
        yield index,digest,kind,image,row["query"],row["label"]
        if all(value>=count for value in count_by_kind.values()):
            break


def chart_ocr_prompt(image,query):
    lines=recognize(image)
    ordered=sorted(lines,key=lambda line:(line["bbox"][1],line["bbox"][0]))
    context=" | ".join(line["text"] for line in ordered)[:900]
    return f"Read this chart. OCR labels, which may contain mistakes: {context}. Question: {query} Answer only the exact answer."


def chart_metrics(rows,key):
    return {"samples":len(rows),"exact_accuracy":sum(row[key]["exact"] for row in rows)/len(rows),
            "relaxed_accuracy":sum(row[key]["relaxed"] for row in rows)/len(rows),
            "mean_seconds":float(np.mean([row[key]["seconds"] for row in rows]))}


def run_charts(output,model):
    classifier=load_json(ROOT/"results/real-classification-experiment.json")
    excluded={item.removeprefix("chart-test-") for item in classifier["partitions"]["test"] if item.startswith("chart-test-")}
    results={}
    for split,count in [("val",6),("test",18)]:
        rows=[]
        for index,digest,kind,image,query,gold in chart_samples(split,count,excluded if split=="test" else None):
            baseline=model.propose(image,query+" Answer only the answer.",max_tokens=24)
            started=time.perf_counter()
            prompt=chart_ocr_prompt(image,query)
            informed=model.propose(image,prompt,max_tokens=24)
            informed["seconds"]=time.perf_counter()-started
            row={"index":index,"image_sha256":digest,"kind":kind,"query":query,"gold":gold}
            for name,value in [("baseline",baseline),("ocr_context",informed)]:
                exact,relaxed=chart_correct(value["proposal"],gold)
                row[name]={"prediction":value["proposal"],"seconds":value["seconds"],"exact":exact,"relaxed":relaxed}
            rows.append(row)
            if len(rows)%6==0:
                print(f"ChartQA {split}: {len(rows)} evaluated",flush=True)
        results[split]={"summary":{key:chart_metrics(rows,key) for key in ("baseline","ocr_context")},"rows":rows}
    selected=max(("baseline","ocr_context"),key=lambda key:results["val"]["summary"][key]["relaxed_accuracy"])
    result={"selection":"One query per distinct image, balanced human/generated groups; excludes earlier test images",
            "selected_on_validation":selected,"validation":results["val"],"test":results["test"]}
    (output/"independent-chartqa-experiment.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return {"selected_on_validation":selected,"validation":results["val"]["summary"],"test":results["test"]["summary"]}


def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    model=VisionModel(ROOT/"models/pretrained/smolvlm-256m")
    receipts=run_receipts(output,model)
    charts=run_charts(output,model)
    return {"receipts":receipts,"charts":charts}

def chart_question(path,checkpoint,question,strategy="ocr_context",profile_name="smoke"):
    """Answer a chart question with optional OCR hints, explicitly as a proposal."""
    from .core import pages,profile
    if strategy not in {"baseline","ocr_context"}:
        raise ValueError("Unknown chart strategy")
    model=VisionModel(checkpoint)
    outputs=[]
    for index,(image,_) in enumerate(pages(path,profile(profile_name)),1):
        prompt=chart_ocr_prompt(image,question) if strategy=="ocr_context" else question+" Answer only the answer."
        outputs.append({"page":index,"strategy":strategy,**model.propose(image,prompt,max_tokens=24)})
    return outputs
