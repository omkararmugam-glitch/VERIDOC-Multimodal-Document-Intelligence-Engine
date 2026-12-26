"""Terminal interface."""
import argparse
import csv
import json
import re
import os
import tempfile
from pathlib import Path

from .core import process, profile, ask, validate
from .doctor import doctor
from .security import load_document, spreadsheet_text, bounded_file


def save(document, output, stem):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    filenames = {extension: output / f"{stem}.{extension}" for extension in ("json","csv","md")}
    # Stage all representations before replacing destination files.
    with tempfile.TemporaryDirectory(dir=output) as directory:
        directory = Path(directory)
        (directory / "json").write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        with (directory / "csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["key","value","page","bbox","evidence","confidence"])
            writer.writeheader()
            for field in document["fields"]:
                writer.writerow({key:spreadsheet_text(value) for key,value in field.items()})
        blocks=[]
        for page in document["pages"]:
            content="\n".join(line["text"] for line in page["lines"])
            # Keep document-provided Markdown, HTML, and remote images inert.
            fence="`"*max(3,1+max((len(match) for match in re.findall(r"`+",content)),default=0))
            blocks.append(f"## Page {page['page']}\n\n{fence}text\n{content}\n{fence}")
        (directory / "md").write_text("\n\n".join(blocks),encoding="utf-8")
        for extension,destination in filenames.items():
            os.replace(directory/extension,destination)


def main():
    parser = argparse.ArgumentParser(prog="veridoc")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    for name in ["process", "extract", "ask", "tables"]:
        command = commands.add_parser(name)
        command.add_argument("--input", required=True, nargs="+")
        command.add_argument("--profile", choices=["smoke", "laptop", "extended"], default="laptop")
        command.add_argument("--output", default="results")
        if name != "tables":
            command.add_argument("--fuse", action="store_true", help="Require agreement between recognition views")
            command.add_argument("--document-model", help="Path to a trained document classifier JSON")
            command.add_argument("--model", help="Path to a trained field classifier JSON")
            command.add_argument("--preprocessing", choices=["raw", "fixed", "adaptive", "auto", "orient"], default="adaptive")
        command.add_argument("--ocr-backend", choices=["windows","rapid","handwriting"], default="windows")
        command.add_argument("--language", help="Installed Windows OCR language tag")
        if name != "tables":
            command.add_argument("--analyze", action="store_true", help="Detect geometric tables, chart marks and tampering indicators")
        if name == "ask":
            command.add_argument("--question", required=True)
    for name in ["validate", "review"]:
        command = commands.add_parser(name)
        command.add_argument("--input", required=True)
    correction = commands.add_parser("correct")
    correction.add_argument("--input", required=True)
    correction.add_argument("--index", required=True, type=int)
    correction.add_argument("--action", required=True, choices=["accept", "reject"])
    correction.add_argument("--key")
    correction.add_argument("--value")
    correction.add_argument("--output", required=True)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--profile", choices=["smoke", "laptop", "extended"], default="smoke")
    bench.add_argument("--output", default="results")
    training = commands.add_parser("train")
    training.add_argument("--output", default="models")
    training.add_argument("--multidomain", action="store_true")
    research = commands.add_parser("research")
    research.add_argument("experiment", choices=["ablation", "fusion", "perception", "domain", "orientation", "external", "handwriting", "advanced", "tables", "classification", "tampering", "robustness", "independent", "digit-lines", "natural-handwriting", "report"])
    research.add_argument("--output", default="results")
    research.add_argument("--ocr-backend",choices=["windows","rapid"],default="windows")
    digits = commands.add_parser("digits")
    digits.add_argument("action", choices=["train", "recognize"])
    digits.add_argument("--output", default="models")
    digits.add_argument("--input")
    digits.add_argument("--model", default="models/handwritten-digit-v1.json")
    vision = commands.add_parser("vision")
    vision.add_argument("--input", required=True)
    vision.add_argument("--checkpoint", required=True)
    vision.add_argument("--question", required=True)
    vision.add_argument("--profile", default="smoke", choices=["smoke", "laptop", "extended"])
    registry = commands.add_parser("registry")
    registry.add_argument("action", choices=["register", "verify", "list", "mlflow"])
    receipt = commands.add_parser("receipt")
    receipt.add_argument("--input", required=True)
    receipt.add_argument("--model", default="models/receipt-total-v1.json")
    receipt.add_argument("--checkpoint")
    receipt.add_argument("--profile", default="laptop", choices=["smoke","laptop","extended"])
    handwriting = commands.add_parser("handwriting")
    handwriting.add_argument("--input", required=True)
    handwriting.add_argument("--checkpoint", default="models/pretrained/trocr-small-handwritten")
    handwriting.add_argument("--digits",action="store_true",help="Use separated-digit recognition")
    handwriting.add_argument("--method",choices=["greedy","beam4","contrast_beam4"],default="contrast_beam4")
    tablevision=commands.add_parser("tablevision")
    tablevision.add_argument("--input",required=True)
    tablevision.add_argument("--checkpoint",default="models/pretrained/table-transformer")
    tamper=commands.add_parser("tamper")
    tamper.add_argument("--input",required=True)
    tamper.add_argument("--model",default="models/texture-anomaly-v1.json")
    chartqa=commands.add_parser("chartqa")
    chartqa.add_argument("--input",required=True)
    chartqa.add_argument("--question",required=True)
    chartqa.add_argument("--checkpoint",default="models/pretrained/smolvlm-256m")
    chartqa.add_argument("--strategy",choices=["baseline","ocr_context"],default="ocr_context")
    chartqa.add_argument("--profile",choices=["smoke","laptop","extended"],default="smoke")
    args = parser.parse_args()
    if args.command == "doctor":
        result = doctor()
    elif args.command == "chartqa":
        from .followup_evaluation import chart_question
        result=chart_question(args.input,args.checkpoint,args.question,args.strategy,args.profile)
    elif args.command == "tamper":
        from .texture_model import predict
        from .core import pages
        result=[{"page":i,"indicators":predict(image,args.model)} for i,(image,_) in enumerate(pages(args.input,profile("smoke")),1)]
    elif args.command == "tablevision":
        from PIL import Image
        from .table_model import TableModel
        with Image.open(bounded_file(args.input, profile("smoke")["max_bytes"])) as image:
            if image.width*image.height>6_000_000:
                parser.error("Table image exceeds pixel limit")
            result=TableModel(args.checkpoint).extract(image.convert("RGB"))
    elif args.command == "handwriting":
        from PIL import Image
        from .handwriting import HandwritingModel
        with Image.open(bounded_file(args.input, profile("smoke")["max_bytes"])) as image:
            if image.width*image.height>4_000_000:
                parser.error("Handwriting line exceeds pixel limit")
            if args.digits:
                from .digits import recognize_digit_line
                result=recognize_digit_line(image,Path("models/handwritten-digit-v1.json"))
            else:
                model=HandwritingModel(args.checkpoint)
                from .handwriting import read_method
                result=read_method(model,image,args.method)
    elif args.command == "receipt":
        from .external_experiment import extract_receipt
        result=extract_receipt(args.input,args.model,args.checkpoint,args.profile)
    elif args.command == "registry":
        from .registry import register, verify
        from .core import ROOT
        if args.action == "register":
            result = register()
        elif args.action == "verify":
            result = verify()
        elif args.action == "mlflow":
            from .mlflow_tracking import sync
            result = sync()
        else:
            result = json.loads((ROOT/"models/registry.json").read_text())
    elif args.command == "vision":
        from .vision import understand
        result = understand(args.input, args.checkpoint, args.question, args.profile)
    elif args.command == "digits":
        from .digits import train, recognize
        if args.action == "train":
            result = train(args.output)
        elif args.input:
            result = recognize(args.input, args.model)
        else:
            parser.error("digits recognize requires --input")
    elif args.command == "research":
        if args.experiment == "ablation":
            from .geometry_experiment import run
            result = run(args.output)
        elif args.experiment == "natural-handwriting":
            from .natural_handwriting import run
            result=run(args.output)
        elif args.experiment == "digit-lines":
            from .digit_followup import run
            result=run(args.output)
        elif args.experiment == "independent":
            from .followup_evaluation import run
            result=run(args.output)
        elif args.experiment == "robustness":
            from .robustness import run
            result=run(args.output)
        elif args.experiment == "tampering":
            from .texture_model import run
            result=run(args.output)
        elif args.experiment == "classification":
            from .real_classification import run
            result=run(args.output)
        elif args.experiment == "tables":
            from .table_model import run
            result=run(args.output)
        elif args.experiment == "advanced":
            from .advanced_audit import run
            result=run(args.output)
        elif args.experiment == "handwriting":
            from .handwriting import run
            result = run(args.output)
        elif args.experiment == "external":
            from .external_experiment import run
            result = run(args.output,args.ocr_backend)
        elif args.experiment == "orientation":
            from .orientation_experiment import run
            result = run(args.output)
        elif args.experiment == "domain":
            from .domain_experiment import run
            result = run(args.output)
        elif args.experiment == "perception":
            from .perception_experiment import run
            result = run(args.output)
        elif args.experiment == "fusion":
            from .fusion_experiment import run
            result = run(args.output)
        else:
            from .core import ROOT
            reports = {}
            for folder, pattern in [(Path(args.output), "*.json"), (ROOT/"models", "*evaluation.json")]:
                for path in sorted(folder.glob(pattern)):
                    if path.name in {"doctor.json","ocr_probe.json"} or not (
                        "benchmark" in path.name or "experiment" in path.name or "audit" in path.name or "evaluation" in path.name):
                        continue
                    data = json.loads(path.read_text(encoding="utf-8"))
                    reports[path.name] = {key:value for key,value in data.items()
                                          if key not in {"rows","predictions","skew_rows","texture_rows","chart_rows",
                                                         "classification_predictions","train_indices","test_indices"}}
            result = reports
    elif args.command == "train":
        if args.multidomain:
            from .train_multidomain import run
            result = run(args.output)
        else:
            from .train_field import train
            result = train(args.output)
    elif args.command == "benchmark":
        from .benchmark import benchmark
        result = benchmark(args.profile, args.output)
        result = {key: value for key, value in result.items() if key != "rows"}
    elif args.command == "correct":
        from .review import resolve
        document = load_document(args.input)
        result = resolve(document, args.index, args.action, args.key, args.value)
        destination = Path(args.output)
        save(result, destination.parent, destination.stem)
    elif args.command in {"validate", "review"}:
        document = load_document(args.input)
        result = validate(document)
        if args.command == "review":
            pending = [item for item in document.get("review", [])
                       if item.get("reason") in {"uncertain_model_prediction", "recognizer_disagreement", "secondary_only_evidence"}]
            result.extend(sorted(pending, key=lambda item: item["confidence"]))
    else:
        result = []
        model = None
        if getattr(args, "model", None):
            from .field_model import FieldModel
            model = FieldModel.load(args.model)
        document_model = None
        if getattr(args, "document_model", None):
            from .document_model import DocumentModel
            document_model = DocumentModel.load(args.document_model)
        limits=profile(args.profile)
        if len(args.input)>limits["max_batch"]:
            parser.error("Batch input count exceeds profile limit")
        if args.command in {"process","extract"}:
            stems=[Path(source).stem.casefold() for source in args.input]
            if len(set(stems))!=len(stems):
                parser.error("Batch inputs have duplicate basenames; process them separately")
        for source in args.input:
            document = process(source, profile(args.profile),
                               mode=getattr(args, "preprocessing", "adaptive"), field_model=model,
                               language=args.language, analyze=getattr(args, "analyze", False) or args.command == "tables",
                               fuse=getattr(args, "fuse", False), document_model=document_model, ocr_backend=args.ocr_backend)
            if args.command == "ask":
                result.append(ask(document, args.question))
            elif args.command == "tables":
                import pymupdf
                detected = [{"page": page["page"], **table}
                            for page in document["pages"] for table in page["tables"]]
                if Path(source).suffix.lower() == ".pdf":
                    with pymupdf.open(source) as pdf:
                        for page in pdf:
                            if any(table["page"] == page.number + 1 for table in detected):
                                continue
                            detected.extend({"page": page.number + 1, "bbox": list(table.bbox),
                                             "cells": table.extract(), "coordinate_system": "pdf_points",
                                             "method": "native_pdf"} for table in page.find_tables().tables)
                result.append(detected)
            else:
                save(document, Path(args.output), Path(source).stem)
                result.append(document)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    from .worker import entrypoint
    entrypoint()
