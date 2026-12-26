"""Independent natural handwriting evaluation on licensed CATMuS line images."""
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageOps

from .core import ROOT
from .benchmark import distance
from .handwriting import HandwritingModel

METHODS=("greedy","beam4","contrast_beam4")


def prepare(image):
    gray=ImageOps.autocontrast(image.convert("L"),cutoff=1)
    pixels=np.asarray(gray)
    ys,xs=np.where(pixels<160)
    if not len(xs):
        return gray.convert("RGB")
    bounds=(max(0,int(xs.min())-8),max(0,int(ys.min())-8),
            min(gray.width,int(xs.max())+9),min(gray.height,int(ys.max())+9))
    return gray.crop(bounds).convert("RGB")


def read_method(model,image,method):
    if method=="contrast_beam4":
        image=prepare(image)
    return model.read(image,num_beams=1 if method=="greedy" else 4,max_tokens=64)


def selected_rows(path,count):
    file=pq.ParquetFile(path)
    selected=set(np.linspace(0,file.metadata.num_rows-1,min(count,file.metadata.num_rows),dtype=int).tolist())
    index=-1
    for batch in file.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            index+=1
            if index not in selected:
                continue
            text=" ".join(str(row["text"]).split())
            if not text:
                continue
            data=row["im"]["bytes"]
            with Image.open(io.BytesIO(data)) as img:
                image=img.convert("RGB")
            yield index,image,text,row.get("shelfmark"),row.get("project")


def metrics(rows,method):
    chars=sum(len(row["truth"]) for row in rows)
    words=sum(len(row["truth"].split()) for row in rows)
    return {"samples":len(rows),"cer":sum(distance(row["truth"],row[method]["text"]) for row in rows)/max(1,chars),
            "wer":sum(distance(row["truth"].split(),row[method]["text"].split()) for row in rows)/max(1,words),
            "exact_accuracy":sum(row[method]["text"]==row["truth"] for row in rows)/len(rows),
            "mean_seconds":float(np.mean([row[method]["seconds"] for row in rows]))}


def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    directory=ROOT/"datasets/catmus-external/data"
    model=HandwritingModel(ROOT/"models/pretrained/trocr-small-handwritten")
    partitions={}
    for split,filename,count in [("calibration","calibration-letter249.parquet",16),
                                 ("historical_test","test-letter245.parquet",30),
                                 ("modern_test","test-modern.parquet",30)]:
        rows=[]
        for index,image,text,shelfmark,project in selected_rows(directory/filename,count):
            row={"index":index,"truth":text,"shelfmark":shelfmark,"project":project}
            for method in METHODS:
                result=read_method(model,image,method)
                row[method]={"text":" ".join(result["text"].split()),"seconds":result["seconds"]}
            rows.append(row)
        partitions[split]={"summary":{method:metrics(rows,method) for method in METHODS},"rows":rows}
        print(f"CATMuS {split}: {len(rows)} lines evaluated",flush=True)
    selected=min(METHODS,key=lambda method:partitions["calibration"]["summary"][method]["cer"])
    combined=partitions["historical_test"]["rows"]+partitions["modern_test"]["rows"]
    report={"selection":"One official training letter shard used only for method selection; two separate official test shards",
            "selected_on_calibration":selected,"partitions":partitions,
            "combined_test":{method:metrics(combined,method) for method in METHODS}}
    (output/"natural-handwriting-experiment.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    return {"selected_on_calibration":selected,"combined_test":report["combined_test"],
            "calibration":partitions["calibration"]["summary"]}
