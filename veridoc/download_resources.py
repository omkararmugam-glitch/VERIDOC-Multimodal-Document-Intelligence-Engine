"""Fetch pinned public model files with a hard total payload cap and SHA-256 provenance."""
import hashlib
import json
from pathlib import Path

import requests

from .security import contained_path
from .core import ROOT

MAX_BYTES = 1_800_000_000  # Reserve 200 MB for package downloads and metadata.
SPECS = [
    ("models","HuggingFaceTB/SmolVLM-256M-Instruct","d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
     "models/pretrained/smolvlm-256m", ("README.md","added_tokens.json","chat_template.json","config.json","generation_config.json","merges.txt","model.safetensors","preprocessor_config.json","processor_config.json","special_tokens_map.json","tokenizer.json","tokenizer_config.json","vocab.json")),
    ("models","microsoft/trocr-small-handwritten","b4648cfa171985a6745f37ddd637e98c0da958ac",
     "models/pretrained/trocr-small-handwritten",("README.md","config.json","generation_config.json","preprocessor_config.json","pytorch_model.bin","sentencepiece.bpe.model","special_tokens_map.json","tokenizer_config.json")),
    ("models","microsoft/table-transformer-structure-recognition-v1.1-all","7587a7ef111d9dcbf8ac695f1376ab7014340a0c",
     "models/pretrained/table-transformer",("README.md","config.json","model.safetensors","preprocessor_config.json")),
    ("datasets","naver-clova-ix/cord-v2","7f0115a4b758a71d6473b8d085751692da2fef98",
     "datasets/cord-v2-external",("README.md","dataset_infos.json","data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet","data/test-00000-of-00001-9c204eb3f4e11791.parquet")),
    ("datasets","HuggingFaceM4/ChartQA","b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
     "datasets/chartqa-external",("README.md","data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet","data/val-00000-of-00001-0f11003c77497969.parquet")),
    ("datasets","CATMuS/modern","a23ea5136db7512c1d9ef08698aac8335c3e3be0","datasets/catmus-external",
      ("README.md",
       ("data/train/L<eng>.C<19>.T<handwritten>.Californie__OAC__SC0033B__Letter_249_.H<80c28>.Part<0>.parquet","data/calibration-letter249.parquet"),
       ("data/test/L<eng>.C<19>.T<handwritten>.Californie__OAC__SC0033B__Letter_245_.H<27acb>.Part<0>.parquet","data/test-letter245.parquet"),
       ("data/test/L<eng>.C<20>.T<handwritten>.nobs_cremma_wikipedia_b06_en.H<24d5c>.Part<0>.parquet","data/test-modern.parquet"))),
]


def fetch(specs):
    budget_file = ROOT/"results/download-budget.json"
    budget_file.parent.mkdir(parents=True,exist_ok=True)
    budget = json.loads(budget_file.read_text()) if budget_file.exists() else {"bytes_received":0,"files":[]}
    budget.setdefault("reserved_bytes",0)
    session = requests.Session()
    for kind,repo,revision,destination,names in specs:
        metadata = session.get(f"https://huggingface.co/api/{kind}/{repo}/revision/{revision}",
                               params={"blobs":"true"}, timeout=30)
        metadata.raise_for_status()
        info = metadata.json()
        files = {item["rfilename"]:item for item in info["siblings"]}
        directory = contained_path(ROOT,destination)
        directory.mkdir(parents=True,exist_ok=True)
        records=[]
        for entry in names:
            name,local_name=entry if isinstance(entry,tuple) else (entry,entry)
            item=files[name]
            expected=item["size"]
            path=contained_path(directory,local_name)
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists() or path.stat().st_size!=expected:
                if budget["bytes_received"]+budget["reserved_bytes"]+expected>MAX_BYTES:
                    raise RuntimeError("Download budget exhausted")
                prefix="datasets/" if kind=="datasets" else ""
                url=f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{name}"
                partial=path.with_suffix(path.suffix+".partial")
                received=0
                # Reserve the full advertised size before streaming, including interrupted attempts.
                budget["reserved_bytes"]+=expected
                budget_file.write_text(json.dumps(budget,indent=2),encoding="utf-8")
                with session.get(url,stream=True,timeout=(20,90)) as response:
                    response.raise_for_status()
                    with partial.open("wb") as handle:
                        for chunk in response.iter_content(1024*1024):
                            received+=len(chunk)
                            if received>expected or budget["bytes_received"]+received>MAX_BYTES:
                                raise RuntimeError("Download exceeded advertised size or budget")
                            handle.write(chunk)
                budget["reserved_bytes"]-=expected
                budget["bytes_received"]+=received
                budget["files"].append({"repository":repo,"file":name,"bytes":received})
                budget_file.write_text(json.dumps(budget,indent=2),encoding="utf-8")
                if received!=expected:
                    raise RuntimeError(f"Incomplete download: {name}")
                partial.replace(path)
            with path.open("rb") as handle:
                digest=hashlib.file_digest(handle,"sha256").hexdigest()
            upstream=item.get("lfs",{}).get("sha256")
            if upstream and digest!=upstream:
                raise RuntimeError(f"Checksum mismatch for {name}")
            records.append({"path":local_name,"sha256":digest,"bytes":expected,**({"remote_path":name} if local_name!=name else {})})
            print(f"Verified {repo}/{name}: {expected} bytes",flush=True)
        (directory/"manifest.json").write_text(json.dumps({"repository":repo,"revision":revision,
            "license":info.get("cardData",{}).get("license"),"records":records},indent=2),encoding="utf-8")
    return budget


if __name__=="__main__":
    print(json.dumps(fetch(SPECS),indent=2))
