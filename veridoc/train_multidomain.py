"""Multi-domain template-disjoint local training and evaluation."""
import hashlib
import json
import random
import time
from pathlib import Path
from collections import Counter

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from .core import ROOT, process, profile, classify
from .field_model import FieldModel, features, candidate
from .document_model import DocumentModel, document_features

# Each domain has three train, one calibration, and two test template families.
DOMAINS = {
    "invoice": [
        ("Invoice for services", "Invoice ID", "Billing Date", "Total"),
        ("Purchase invoice", "Invoice Number", "Issue Date", "Grand Total"),
        ("Billing statement", "Bill ID", "Date Issued", "Amount Due"),
        ("Invoice payment request", "Invoice Ref", "Invoice Date", "Balance Due"),
        ("Payment invoice", "Billing Reference", "Statement Date", "Final Total"),
        ("Service bill", "Billing Number", "Charge Date", "Amount Payable"),
    ],
    "financial_report": [
        ("Annual financial report", "Total Assets", "Total Liabilities", "Net Profit"),
        ("Balance sheet statement", "Assets", "Liabilities", "Net Income"),
        ("Financial results summary", "Asset Value", "Debt", "Profit"),
        ("Quarterly financial position", "Asset Total", "Liability Total", "Earnings"),
        ("Financial position report", "Assets Value", "Outstanding Liabilities", "Net Earnings"),
        ("Balance sheet review", "Assets Total", "Liability Amount", "Profit Amount"),
    ],
    "research_paper": [
        ("Research article abstract", "Paper Title", "Author", "Publication Date"),
        ("Scientific research paper", "Study Title", "Primary Author", "Published Date"),
        ("Research findings methods references", "Article Title", "Authors", "Date Published"),
        ("Academic research study", "Research Title", "Lead Author", "Release Date"),
        ("Scientific study results", "Manuscript Title", "Corresponding Author", "Publication Day"),
        ("Research manuscript findings", "Paper Name", "Research Author", "Article Date"),
    ],
    "form": [
        ("Registration application form", "Applicant Name", "Email Address", "Phone Number"),
        ("Contact information form", "Full Name", "Contact Email", "Telephone"),
        ("Enrollment form details", "Participant Name", "Email", "Mobile Number"),
        ("Application form", "Name of Applicant", "Email Contact", "Contact Number"),
        ("Personal registration form", "Registrant Name", "Email ID", "Phone Contact"),
        ("Membership application", "Member Name", "Electronic Mail", "Mobile Phone"),
    ],
    "technical_manual": [
        ("Technical manual setup instructions", "Model Number", "Serial Number", "Revision"),
        ("Equipment operation manual", "Device Model", "Serial ID", "Version"),
        ("Maintenance instructions manual", "Product Model", "Serial Code", "Document Revision"),
        ("Installation instruction guide", "Model ID", "Unit Serial", "Revision Number"),
        ("User guide operating instructions", "Equipment Model", "Device Serial", "Manual Version"),
        ("Technical service guide", "Product Model Number", "Serial Reference", "Revision Code"),
    ],
    "unknown": [
        ("Office notice and announcements", "Room", "Floor", "Notice"),
        ("Community events bulletin", "Hall", "Section", "Message"),
        ("General information memo", "Location", "Desk", "Note"),
        ("Administrative update", "Area", "Seat", "Comment"),
        ("Visitor information notice", "Building", "Level", "Reminder"),
        ("Weekly community bulletin", "Meeting Room", "Zone", "Announcement"),
    ],
}
KEYS = {
    "invoice": ("invoice id","date","total"),
    "financial_report": ("assets","liabilities","profit"),
    "research_paper": ("title","author","date"),
    "form": ("name","email","phone"),
    "technical_manual": ("model number","serial number","revision"),
    "unknown": ("other","other","other"),
}


def values(domain,rng):
    code = rng.randrange(10000,99999)
    date = f"2026-{rng.randrange(1,13):02}-{rng.randrange(1,29):02}"
    amount = lambda: f"{rng.randrange(100,9000)}.{rng.randrange(100):02}"
    if domain=="invoice":
        return [f"IN-{code}",date,amount()]
    if domain=="financial_report":
        return [amount(),amount(),amount()]
    if domain=="research_paper":
        return [f"Study of Material {code}",rng.choice(["Alex Rao","Mira Chen","Sam Patel"]),date]
    if domain=="form":
        name = rng.choice(["Asha Rao","Jamie Chen","Morgan Patel"])
        return [name,f"user{code}@example.test",f"555-{rng.randrange(100,999)}-{rng.randrange(1000,9999)}"]
    if domain=="technical_manual":
        return [f"MD-{code}",f"SN-{rng.randrange(10000,99999)}",f"R{rng.randrange(1,30)}"]
    return [str(code),str(rng.randrange(1,50)),"Check notice board"]


def generate(directory):
    rng = random.Random(20261227)
    records = []
    font = ImageFont.truetype("arial.ttf",30)
    heading = ImageFont.truetype("arialbd.ttf",34)
    for domain,templates in DOMAINS.items():
        for index,(title,*labels) in enumerate(templates):
            split = "train" if index<3 else "calibration" if index==3 else "test"
            for sample in range(3 if split=="train" else 2):
                fields = list(zip(KEYS[domain],labels,values(domain,rng)))
                fields.append(("other","Page Number",str(rng.randrange(1,9))))
                rng.shuffle(fields)
                image = Image.new("RGB",(1000,420),"white")
                draw = ImageDraw.Draw(image)
                x = 35+index*7
                draw.text((x,25),title,font=heading,fill="black")
                lines = [{"text":title,"bbox":list(draw.textbbox((x,25),title,font=heading))}]
                for row,(_,label,value) in enumerate(fields):
                    text = f"{label}: {value}"
                    y = 95+row*65
                    draw.text((x,y),text,font=font,fill="black")
                    lines.append({"text":text,"bbox":list(draw.textbbox((x,y),text,font=font))})
                condition = "clean"
                if sample==1 and split!="train":
                    image = image.filter(ImageFilter.GaussianBlur(1.35))
                    condition = "blur"
                name = f"{domain}-{index}-{sample}.png"
                path = directory/name
                image.save(path)
                records.append({"path":name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"domain":domain,
                    "split":split,"template":f"{domain}-{index}","condition":condition,
                    "fields":[{"key":k,"label":l,"value":v} for k,l,v in fields],"lines":lines})
    (directory/"manifest.json").write_text(json.dumps({"seed":20261227,"provenance":"Original synthetic multi-domain templates",
        "records":records},indent=2),encoding="utf-8")
    return records


def fit(train_x,train_y,cal_x,cal_y,layout=None):
    vectorizer = DictVectorizer()
    model = LogisticRegression(max_iter=400,random_state=2026)
    model.fit(vectorizer.fit_transform(train_x),train_y)
    logits = model.decision_function(vectorizer.transform(cal_x))
    classes = model.classes_.tolist()
    targets = np.array([classes.index(y) for y in cal_y])
    def loss(temp):
        return float(-np.log(softmax(logits/temp,axis=1)[np.arange(len(targets)),targets].clip(1e-12)).mean())
    temperature = float(minimize_scalar(loss,bounds=(0.2,10),method="bounded").x)
    probabilities = softmax(logits/temperature,axis=1)
    threshold = 1.0
    for option in np.linspace(0.2,0.99,80):
        accepted = probabilities.max(axis=1)>=option
        if accepted.any() and np.mean(probabilities.argmax(axis=1)[accepted]==targets[accepted])>=0.90:
            threshold = float(option)
            break
    artifact = {"version":2,"classes":classes,"vocabulary":vectorizer.vocabulary_,"weights":model.coef_.tolist(),
        "intercept":model.intercept_.tolist(),"temperature":temperature,"threshold":threshold}
    if layout is not None:
        artifact["layout"] = layout
    return artifact


def run(output):
    started = time.perf_counter()
    directory = ROOT/"datasets"/"multidomain-v1"
    directory.mkdir(parents=True,exist_ok=True)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    records = generate(directory)
    partitions = {split:[] for split in ("train","calibration","test")}
    for record in records:
        if record["split"]=="train":
            doc = {"pages":[{"page":1,"width":1000,"height":420,"columns":1,"lines":record["lines"]}]}
        else:
            doc = process(directory/record["path"],profile("smoke"),mode="raw")
        partitions[record["split"]].append((record,doc))
    train,cal,test = (partitions[split] for split in ("train","calibration","test"))
    documents = {}
    for layout in (False,True):
        artifact = fit([document_features(d,layout) for _,d in train],[r["domain"] for r,_ in train],
                       [document_features(d,layout) for _,d in cal],[r["domain"] for r,_ in cal],layout)
        name = "document-model-v1" if layout else "document-text-v1"
        (output/(name+".json")).write_text(json.dumps(artifact),encoding="utf-8")
        documents[name] = DocumentModel(artifact)
    def samples(partition):
        xs,ys = [],[]
        for record,doc in partition:
            target = {field["value"]:field["key"] for field in record["fields"]}
            for page in doc["pages"]:
                for line in page["lines"]:
                    parsed = candidate(line["text"])
                    if parsed:
                        label,value=parsed
                        xs.append(features(label,value))
                        ys.append(target.get(value,"other"))
        return xs,ys
    tx,ty = samples(train)
    cx,cy = samples(cal)
    artifact = fit(tx,ty,cx,cy)
    (output/"field-model-v2.json").write_text(json.dumps(artifact),encoding="utf-8")
    field_model = FieldModel(artifact)
    predictions = []
    stats = Counter()
    pairs = []
    for record,doc in test:
        truth = {(f["key"],f["value"]) for f in record["fields"] if f["key"]!="other"}
        fields,review = field_model.extract(doc["pages"][0])
        found = {(f["key"],f["value"]) for f in fields}
        stats.update({"tp":len(found&truth),"fp":len(found-truth),"fn":len(truth-found),"review":len(review)})
        for line in doc["pages"][0]["lines"]:
            parsed = candidate(line["text"])
            if parsed:
                key,confidence = field_model.predict(*parsed)
                expected = next((f["key"] for f in record["fields"] if f["value"]==parsed[1]),"other")
                pairs.append((confidence,int(key==expected)))
        predictions.append({"path":record["path"],"truth":record["domain"],"rule":classify(doc),
            "models":{name:model.predict(doc) for name,model in documents.items()},
            "fields":fields,"review":review,"truth_fields":record["fields"],"ocr":doc["pages"][0]["lines"]})
    truth = [r["truth"] for r in predictions]
    classification = {"rule_accuracy":sum(r["rule"]==r["truth"] for r in predictions)/len(predictions)}
    for name in documents:
        predicted = [r["models"][name]["label"] for r in predictions]
        classification[name] = {"accuracy":sum(a==b for a,b in zip(truth,predicted))/len(truth),
            "coverage":sum(not r["models"][name]["abstained"] for r in predictions)/len(truth),
            "per_class":classification_report(truth,predicted,output_dict=True,zero_division=0)}
    tp,fp,fn = [stats[key] for key in ("tp","fp","fn")]
    ece = 0.0
    for i in range(10):
        bucket = [(c,y) for c,y in pairs if min(9,int(c*10))==i]
        if bucket:
            ece += len(bucket)/len(pairs)*abs(np.mean([c for c,_ in bucket])-np.mean([y for _,y in bucket]))
    report = {"train_documents":len(train),"calibration_documents":len(cal),"test_documents":len(test),
              "classification":classification,"fields":{"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
              "f1":2*tp/max(1,2*tp+fp+fn),"tp":tp,"fp":fp,"fn":fn,"review":stats["review"],
              "candidate_ece":float(ece)},"seconds":time.perf_counter()-started,
              "rss_mib":psutil.Process().memory_info().rss/2**20,"predictions":predictions}
    (output/"multidomain-evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {k:v for k,v in report.items() if k!="predictions"}
