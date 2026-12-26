"""Local pretrained table structure recognition on bounded table images."""
import json
import hashlib
import time
from pathlib import Path
from .security import verify_manifest
from PIL import Image,ImageDraw,ImageFont
from .core import ROOT
from .rapid_ocr import recognize


class TableModel:
    def __init__(self,checkpoint):
        if (Path(checkpoint)/"manifest.json").is_file():
            verify_manifest(checkpoint)
        import torch
        from transformers import AutoImageProcessor,AutoModelForObjectDetection,TableTransformerConfig
        torch.set_num_threads(min(4,torch.get_num_threads()))
        self.torch=torch
        self.processor=AutoImageProcessor.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
        configuration=json.loads((Path(checkpoint)/"config.json").read_text(encoding="utf-8"))
        configuration["dilation"]=bool(configuration.get("dilation"))
        configuration["use_pretrained_backbone"]=False
        config=TableTransformerConfig.from_dict(configuration)
        self.model=AutoModelForObjectDetection.from_pretrained(checkpoint,config=config,local_files_only=True,trust_remote_code=False,
                                                              use_safetensors=True).eval()

    def extract(self,image):
        width,height=image.size
        start=time.perf_counter()
        scale=800/max(width,height)
        inputs=self.processor(images=image,return_tensors="pt",size={"height":round(height*scale),"width":round(width*scale)})
        with self.torch.inference_mode():
            outputs=self.model(**inputs)
        detections=self.processor.post_process_object_detection(outputs,threshold=0.5,
                                      target_sizes=self.torch.tensor([(height,width)]))[0]
        objects=[{"label":self.model.config.id2label[int(label)],"score":float(score),"bbox":box.tolist()}
                 for score,label,box in zip(detections["scores"],detections["labels"],detections["boxes"])]
        rows=sorted([item["bbox"] for item in objects if item["label"]=="table row"],key=lambda box:box[1])
        columns=sorted([item["bbox"] for item in objects if item["label"]=="table column"],key=lambda box:box[0])
        lines=recognize(image)
        cells=[]
        evidence=[]
        for row in rows:
            values=[]
            for col in columns:
                box=[col[0],row[1],col[2],row[3]]
                matches=[]
                for line in lines:
                    l,t,r,b=line["bbox"]
                    if box[0] <= (l+r)/2 <= box[2] and box[1] <= (t+b)/2 <= box[3]:
                        matches.append(line)
                values.append(" ".join(item["text"] for item in matches))
                evidence.append({"row":len(cells),"column":len(values)-1,"bbox":box,"source_lines":matches})
            cells.append(values)
        return {"cells":cells,"objects":objects,"evidence":evidence,"seconds":time.perf_counter()-start}


def run(output):
    directory=ROOT/"datasets"/"table-transformer-v1"
    directory.mkdir(parents=True,exist_ok=True)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    model=TableModel(ROOT/"models/pretrained/table-transformer")
    font=ImageFont.truetype("arial.ttf",30)
    records=[]
    for ruled in (True,False):
        for size in (2,3,4):
            image=Image.new("RGB",(700,500),"white")
            draw=ImageDraw.Draw(image)
            xs=[int(40+620*i/size) for i in range(size+1)]
            ys=[int(40+420*i/size) for i in range(size+1)]
            if ruled:
                for x in xs:
                    draw.line((x,ys[0],x,ys[-1]),fill="black",width=2)
                for y in ys:
                    draw.line((xs[0],y,xs[-1],y),fill="black",width=2)
            truth=[]
            for row in range(size):
                values=[]
                for col in range(size):
                    value=f"{row+1}{col+1}"
                    draw.text((xs[col]+20,ys[row]+20),value,font=font,fill="black")
                    values.append(value)
                truth.append(values)
            path=directory/f"{'ruled' if ruled else 'borderless'}-{size}.png"
            image.save(path)
            result=model.extract(image)
            predicted=result["cells"]
            matches=sum(r<len(predicted) and c<len(predicted[r]) and predicted[r][c]==truth[r][c]
                        for r in range(size) for c in range(size))
            records.append({"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"truth":truth,
                            "ruled":ruled,"correct_cells":matches,"target_cells":size*size,
                            "topology_exact":len(predicted)==size and all(len(row)==size for row in predicted),**result})
    (directory/"manifest.json").write_text(json.dumps({"provenance":"Original ruled and borderless table images",
        "records":[{k:r[k] for k in ("path","sha256","truth","ruled")} for r in records]},indent=2),encoding="utf-8")
    predicted_cells=sum(sum(len(row) for row in record["cells"]) for record in records)
    correct_cells=sum(record["correct_cells"] for record in records)
    target_cells=sum(record["target_cells"] for record in records)
    report={"cell_precision":correct_cells/max(1,predicted_cells),"cell_f1":2*correct_cells/max(1,predicted_cells+target_cells),"samples":len(records),"topology_exact":sum(r["topology_exact"] for r in records),
            "cell_exact_accuracy":sum(r["correct_cells"] for r in records)/sum(r["target_cells"] for r in records),
            "mean_seconds":sum(r["seconds"] for r in records)/len(records),"rows":records}
    (output/"table-transformer-experiment.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {k:v for k,v in report.items() if k!="rows"}
