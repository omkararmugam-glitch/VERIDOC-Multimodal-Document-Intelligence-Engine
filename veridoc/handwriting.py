"""Local line handwriting recognizer with official TrOCR checkpoint."""
from pathlib import Path
import time
import json
import hashlib
import numpy as np
from PIL import Image,ImageOps

from .core import ROOT
from .benchmark import distance
from .security import verify_manifest


class HandwritingModel:
    def __init__(self, checkpoint):
        checkpoint=Path(checkpoint)
        manifest=verify_manifest(checkpoint)
        if (manifest.get("repository")!="microsoft/trocr-small-handwritten"
                or manifest.get("revision")!="b4648cfa171985a6745f37ddd637e98c0da958ac"):
            raise ValueError("Only the pinned official TrOCR checkpoint is supported")
        weight=next(item for item in manifest["records"] if item["path"]=="pytorch_model.bin")
        if weight["sha256"]!="1b83102cbc1520dee1c3937ac334da83da18cf4683d46ebd1bd4e93ebe584dd7":
            raise ValueError("TrOCR checkpoint does not match pinned upstream weights")
        import torch
        from transformers import TrOCRProcessor,VisionEncoderDecoderModel,ViTImageProcessor,XLMRobertaTokenizer
        import sentencepiece
        torch.set_num_threads(min(4,torch.get_num_threads()))
        self.torch=torch
        sp=sentencepiece.SentencePieceProcessor(model_proto=(checkpoint/"sentencepiece.bpe.model").read_bytes())
        vocabulary=[("<s>",0.0),("<pad>",0.0),("</s>",0.0),("<unk>",0.0)]
        vocabulary.extend((sp.id_to_piece(i),sp.get_score(i)) for i in range(3,sp.vocab_size()))
        vocabulary.append(("<mask>",0.0))
        tokenizer=XLMRobertaTokenizer(vocab=vocabulary)
        image_processor=ViTImageProcessor.from_pretrained(checkpoint,local_files_only=True)
        self.processor=TrOCRProcessor(image_processor=image_processor,tokenizer=tokenizer)
        self.model=VisionEncoderDecoderModel.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False,
                                                               use_safetensors=False,weights_only=True,dtype=torch.float32).eval()

    def read(self,image,num_beams=1,max_tokens=32):
        start=time.perf_counter()
        image=image.convert("RGB")
        image.thumbnail((1400,500))
        pixels=self.processor(images=image,return_tensors="pt").pixel_values
        with self.torch.inference_mode():
            predicted=self.model.generate(pixels,max_new_tokens=max_tokens,do_sample=False,num_beams=num_beams)
        return {"text":self.processor.batch_decode(predicted,skip_special_tokens=True)[0].strip(),
                "seconds":time.perf_counter()-start}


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



def run(output):
    from sklearn.datasets import load_digits
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    directory=ROOT/"datasets"/"handwritten-lines-v1"
    directory.mkdir(parents=True,exist_ok=True)
    data=load_digits()
    test=json.loads((ROOT/"models/handwritten-digit-evaluation.json").read_text())["test_indices"]
    records=[]
    model=HandwritingModel(ROOT/"models/pretrained/trocr-small-handwritten")
    for index in range(6):
        selected=test[index*4:index*4+4]
        image=Image.new("RGB",(360,100),"white")
        truth=""
        for position,ident in enumerate(selected):
            tile=Image.fromarray((255-data.images[ident]*255/16).astype("uint8")).resize((60,60),Image.Resampling.BICUBIC).convert("RGB")
            image.paste(tile,(20+position*80,20))
            truth+=str(data.target[ident])
        path=directory/f"line-{index}.png"
        image.save(path)
        prediction=model.read(image)
        observed=prediction["text"].replace(" ","")
        records.append({"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"truth":truth,
                        "indices":selected,"prediction":prediction["text"],"cer":distance(truth,observed)/len(truth),
                        "seconds":prediction["seconds"]})
    (directory/"manifest.json").write_text(json.dumps({"provenance":"Composite lines of held-out bundled UCI handwritten digit images",
                                                         "records":records},indent=2),encoding="utf-8")
    report={"samples":len(records),"exact_accuracy":sum(r["truth"]==r["prediction"].replace(" ","") for r in records)/len(records),
            "mean_cer":sum(r["cer"] for r in records)/len(records),"mean_seconds":sum(r["seconds"] for r in records)/len(records),
            "rows":records,"limitations":"Composited handwritten digit lines, not natural handwritten sentences."}
    (output/"handwriting-experiment.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {k:v for k,v in report.items() if k!="rows"}

_HANDWRITING_MODEL=None


def recognize_page(image):
    """Segment horizontally separated handwritten lines, retaining page coordinates."""
    global _HANDWRITING_MODEL
    if _HANDWRITING_MODEL is None:
        _HANDWRITING_MODEL=HandwritingModel(ROOT/"models/pretrained/trocr-small-handwritten")
    from scipy import ndimage
    gray=np.asarray(image.convert("L"))
    ink=gray<min(210,float(np.percentile(gray,20))+35)
    active=ink.sum(axis=1)>max(2,image.width*0.003)
    active=ndimage.binary_closing(active,structure=np.ones(5,dtype=bool))
    labels,count=ndimage.label(active)
    lines=[]
    for index in range(1,count+1):
        ys=np.flatnonzero(labels==index)
        if len(ys)<8:
            continue
        y0,y1=max(0,int(ys[0])-4),min(image.height,int(ys[-1])+5)
        xs=np.flatnonzero(ink[y0:y1].any(axis=0))
        if not len(xs):
            continue
        x0,x1=max(0,int(xs[0])-4),min(image.width,int(xs[-1])+5)
        text=read_method(_HANDWRITING_MODEL,image.crop((x0,y0,x1,y1)),"contrast_beam4")["text"]
        if text:
            lines.append({"text":text,"bbox":[x0,y0,x1,y1]})
    return lines
