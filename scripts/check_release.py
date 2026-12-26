"""Run the local equivalent of the release CI checks and validate the wheel."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT, env=None):
    subprocess.run([sys.executable,*args],cwd=cwd,env=env,check=True)


def main():
    run("-m","compileall","-q","veridoc","tests","scripts")
    run("-m","pytest","-q")
    run("-m","bandit","-r","veridoc","scripts","-lll","-ii")
    with tempfile.TemporaryDirectory() as temporary:
        staging=Path(temporary)
        run("-m","build","--wheel","--no-isolation","--outdir",str(staging))
        wheel=next(staging.glob("veridoc-*.whl"))
        with zipfile.ZipFile(wheel) as archive:
            required={"veridoc/profiles.json","veridoc/windows_ocr.ps1","veridoc/worker.py"}
            if not required<=set(archive.namelist()):
                raise RuntimeError("Wheel is missing runtime assets")
        installed=staging/"installed"
        run("-m","pip","install","--no-index","--no-deps","--target",str(installed),str(wheel))
        work=staging/"smoke"
        work.mkdir()
        env=dict(os.environ,PYTHONPATH=str(installed),PYTHONUTF8="1")
        import pymupdf
        example=work/"invoice.pdf"
        with pymupdf.open() as document:
            page=document.new_page()
            page.insert_text((30,50),"Total: 123.45")
            document.save(example)
        run("-m","veridoc.cli","extract","--input",str(example),"--profile","smoke","--output",str(work/"output"),cwd=work,env=env)
        data=json.loads((work/"output/invoice.json").read_text(encoding="utf-8"))
        if data["fields"][0]["value"]!="123.45":
            raise RuntimeError("Installed wheel extraction failed")
        # Preserve the tested wheel, without bundling models or datasets.
        dist=ROOT/"dist"
        dist.mkdir(exist_ok=True)
        (dist/wheel.name).write_bytes(wheel.read_bytes())
    print("Local CI, build, installed-wheel extraction, and high-severity static scan passed.")


if __name__=="__main__":
    main()
