# VERIDOC

**Evidence-grounded and resource-adaptive multimodal document intelligence**

Local-first, terminal-based Python research framework for PDF and image ingestion, OCR, layout analysis, structured extraction, visual reasoning, evidence validation and uncertainty review. The tested release is a laptop-scale research baseline using CPU inference.

## Start here

On the existing Windows workspace, activate its provisioned environment or call its interpreter directly. Python 3.12 was used throughout validation.

~~~powershell
.\.venv\Scripts\python.exe -m veridoc.cli doctor
.\.venv\Scripts\python.exe -m veridoc.cli process --input results/ocr_probe.png --profile smoke
.\.venv\Scripts\python.exe -m veridoc.cli ask --input results/ocr_probe.png --question "What is the invoice total?"
~~~

The JSON output preserves recognized content, source page coordinates, extraction confidence when available, and review items. CSV cells containing spreadsheet formula prefixes are escaped. Markdown source text is fenced. The CLI supervises document-processing workers using profile memory and execution limits.

## Capabilities

| Task | Example command after activating .venv |
|---|---|
| PDF or image extraction | python -m veridoc.cli process --input document.pdf |
| CPU RapidOCR | python -m veridoc.cli process --input scan.png --ocr-backend rapid --preprocessing raw |
| Handwriting | python -m veridoc.cli process --input handwriting.png --ocr-backend handwriting --preprocessing raw |
| Automatic cardinal orientation | python -m veridoc.cli process --input rotated.png --preprocessing orient |
| Trained document and field extraction | python -m veridoc.cli extract --input form.png --document-model models/document-model-v1.json --model models/field-model-domain-v2.json |
| Receipt total with visual fallback | python -m veridoc.cli receipt --input receipt.png --model models/receipt-total-rapid-v1.json --checkpoint models/pretrained/smolvlm-256m |
| Ruled or native table extraction | python -m veridoc.cli tables --input document.pdf |
| Pretrained table structure | python -m veridoc.cli tablevision --input table.png |
| Visual proposal | python -m veridoc.cli vision --input document.png --checkpoint models/pretrained/smolvlm-256m --question "Describe the layout" |
| Source validation | python -m veridoc.cli validate --input results/document.json |
| Uncertainty review | python -m veridoc.cli review --input results/document.json |
| Controlled texture indicators | python -m veridoc.cli tamper --input image.png |
| MLflow synchronization | python -m veridoc.cli registry mlflow |

Visual proposals are labeled unverified. Texture indicators are limited experimental signals. Human correction requires source evidence and records review history.

## Measured results

| Evaluation | Result |
|---|---:|
| CORD v2 E8 receipt totals (12 receipts) | 91.67% exact; 100% accuracy among 11 accepted |
| CORD E3 OCR/layout ranker (same receipts) | 100% exact |
| CORD E8 annotated evidence localization | 9/11 accepted boxes at IoU ≥ 0.5 |
| Synthetic domain-guided field extraction (24 documents) | 89.09% F1 |
| Table Transformer (6 synthetic tables) | 98.31% exact-cell F1 |
| ChartQA (6 queries) | 16.67% exact |
| TrOCR digit-line composite pilot (6 lines) | 33.33% exact |
| Learned texture detector (12 altered and 12 original receipts) | 12/12 injected localized; 0/12 original alerts |
| Multi-page sum questions (3 synthetic PDFs) | 3/3 correct |

The OCR-only CORD ranker performed better than the selective multimodal pipeline on this small sample. Chart and handwriting accuracy are material limitations.

![Matched receipt ablations and robustness](results/final-ablation.png)

## Reproduce and verify

- [Reproducibility guide](REPRODUCIBILITY.md)
- [Architecture](ARCHITECTURE.md)
- [Security audit](SECURITY.md)
- [Technical report](TECHNICAL_REPORT.md)
- Research manuscript is retained locally pending publication review.
- [Phase checklist](PLAN.md)
- [Benchmark manifest](datasets/VERIDOC-Bench.json)
- [MLflow summary](results/mlflow-summary.json)

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/check_release.py
.\.venv\Scripts\python.exe -m veridoc.cli registry verify
~~~

The project-local environment, external corpus files, pretrained weights and MLflow database are intentionally excluded from source control. The reproducibility guide records exact environment versions, model/dataset sources and commands. The wheel contains the software and default profiles; model artifacts and datasets remain separate.

## Scope

All 28 development phases have a locally tested research baseline. The GitHub repository and hosted CI workflow are configured; see the Actions run and STATUS.md for current results. No paper submission was performed. See the security report for the dependency advisory review and residual risks. Real-world generalization, open-ended semantic verification and forensic authentication require further independent evaluation.


## Expanded independent evaluation

| Follow-up | Measured result |
|---|---:|
| Frozen CORD ranker on 83 previously unused eligible test receipts | 81.93% exact |
| Evidence-routed policy on the same 83 receipts | 67.47% exact, 90.32% accepted accuracy, 74.70% coverage |
| ChartQA baseline / OCR-context prompt, 36 new images | 8.33% / 33.33% normalized exact |
| CATMuS natural handwriting raw / contrast and beam search, 42 lines | 49.65% / 13.54% CER |
| Separated handwritten digit lines, 40 composites | 70% candidate exact, 85.71% accepted accuracy at 70% coverage |

The chart prompt and handwriting preprocessing methods were selected on separate calibration samples. The receipt ranker remained frozen. These are bounded subset evaluations.

~~~powershell
.\.venv\Scripts\python.exe -m veridoc.cli chartqa --input chart.png --question "What is the largest value?"
.\.venv\Scripts\python.exe -m veridoc.cli handwriting --input line.png --method contrast_beam4
.\.venv\Scripts\python.exe -m veridoc.cli handwriting --input digits.png --digits
.\.venv\Scripts\python.exe -m veridoc.cli research independent
.\.venv\Scripts\python.exe -m veridoc.cli research natural-handwriting
~~~

Raw results are in results/independent-cord-experiment.json, results/independent-chartqa-experiment.json, results/natural-handwriting-experiment.json and results/digit-line-followup-experiment.json.
