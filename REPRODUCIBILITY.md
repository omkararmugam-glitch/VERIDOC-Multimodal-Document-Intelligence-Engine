# Reproducibility guide

## Environment

Tested on Windows 11, Python 3.12.10, 32 logical CPU threads, 15.21 GiB RAM and an NVIDIA RTX 5050 Laptop GPU (8151 MiB VRAM). The project uses local CPU inference. Original experiments used PyTorch 2.6.0+cpu and Transformers 5.16.1. Phase 27 security validation uses the patched environment recorded in requirements-lock.txt. Historical metrics remain tied to the original recorded runs; upgraded dependencies were tested with integration and targeted smoke inference.

Use the existing .venv on this machine. For a new Windows installation, create a dedicated Python 3.12 venv and install the project dependencies using the pinned reference lock. Install CPU torch and torchvision from their official CPU index separately; do not use GPU wheels for the laptop profile without measuring suitability.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.13.0+cpu torchvision==0.28.0+cpu
.\.venv\Scripts\python.exe -m pip install -e ".[model,ocr,tracking,vision,research,test,audit]"
~~~

The exact installed Windows dependency closure is in requirements-lock.txt. CPU-wheel suffixes and platform markers are specific to this environment; use the lock for reproducibility rather than assuming it is portable to Linux.

## Models and data

Model and dataset manifests contain repository revisions, SHA-256 digests and declared licenses. External resources are separate from the software wheel. The existing workspace already contains them. On a new machine, explicitly authorize and provision the pinned resources through the download module; it enforces a payload budget and does not run automatically during inference.

~~~powershell
.\.venv\Scripts\python.exe -m veridoc.download_resources
~~~

Sources: CORD v2 (CC BY 4.0), ChartQA (GPL-3.0 according to its dataset card), SmolVLM (Apache-2.0), Table Transformer (MIT), official TrOCR small handwritten (model card does not specify a license). RapidOCR bundled model weights are Apache-2.0. Do not redistribute third-party assets outside their applicable terms.

## Evaluation commands

| Experiment | Command |
|---|---|
| E0–E2 synthetic OCR | python -m veridoc.cli benchmark --profile laptop |
| Invoice classifier | python -m veridoc.cli train --output models |
| Multi-domain training | python -m veridoc.cli train --multidomain |
| Geometry and review | python -m veridoc.cli research ablation |
| Cardinal orientation | python -m veridoc.cli research orientation |
| Recognition agreement | python -m veridoc.cli research fusion |
| Domain conditioning | python -m veridoc.cli research domain |
| External Windows OCR and VLM | python -m veridoc.cli research external --ocr-backend windows |
| External RapidOCR and VLM | python -m veridoc.cli research external --ocr-backend rapid |
| External robustness | python -m veridoc.cli research robustness |
| Real classification | python -m veridoc.cli research classification |
| Pretrained tables | python -m veridoc.cli research tables |
| Handwriting | python -m veridoc.cli research handwriting |
| Evidence, grids, multilingual | python -m veridoc.cli research advanced |
| Controlled tamper training | python -m veridoc.cli research tampering |
| Measured figure | python scripts/plot_final.py |

Run each using the project interpreter. These commands write to their documented report locations. Preserve existing run JSON before intentionally re-running an experiment if historical comparison matters. Stochastic seeds and data partitions are recorded in each source and report. The external CORD test set is reused for matched ablations and robustness, so these runs are not independent replications.

## Integrity and CI

~~~powershell
.\.venv\Scripts\python.exe -m veridoc.cli registry verify
.\.venv\Scripts\python.exe -m veridoc.cli registry mlflow
.\.venv\Scripts\python.exe scripts/check_release.py
~~~

The local release check compiles sources, executes pytest, checks high-severity Bandit findings, builds a wheel and installs it into a temporary target for extraction from a generated PDF from outside the source directory. The pinned GitHub Actions workflow performs equivalent checks with public package installation. Hosted CI is configured on the provided GitHub repository. Consult the repository Actions page and STATUS.md for verification. No credentials or deployment are required for the local release check.

See results/security/ for the original and remediated dependency-advisory scans and static scan. Security-advisory verification is time-dependent.
