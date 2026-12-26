# VERIDOC implementation plan — phases 1–28

Status **complete (local baseline)** means the capability is implemented and executed under the laptop research profile. Research limitations are retained; no production-grade performance threshold or generalization is inferred.

| Phase | Local acceptance and evidence | Status |
|---|---|---|
| 1 | Hardware, RAM, CUDA, installed dependency profiling | Complete |
| 2 | Seven foundational papers, reported metrics and experiment protocol | Complete (local baseline) |
| 3 | Modular Python CLI and resource profiles | Complete |
| 4 | Versioned synthetic and external datasets, SHA-256, licenses, pinned revisions | Complete |
| 5 | Bounded PDF/image rendering and native/scanned routing | Complete |
| 6 | Blur, contrast, noise, skew, foreground and layout complexity scores | Complete |
| 7 | Windows OCR and CPU RapidOCR, actual experiments | Complete |
| 8 | Adaptive preprocessing, EXIF, deskew and cardinal correction | Complete (local baseline) |
| 9 | Supervised classification over synthetic and real receipt/chart inputs; 48-document evaluation | Complete (local baseline) |
| 10 | Geometry and two-column ordering, table regions and reading-order evidence | Complete (local baseline) |
| 11 | TrOCR line and multi-line page recognition, bundled digit baseline and multilingual OCR pilot | Complete (local baseline) |
| 12 | Native/scanned ruled tables, pretrained Table Transformer, ChartQA pilot | Complete (local baseline) |
| 13 | SmolVLM pretrained checkpoint executed locally under CPU resource limits | Complete |
| 14 | Canonical fields, multi-domain schema and real CORD total model | Complete (local baseline) |
| 15 | Evidence-grounded field QA, extractive summaries, cross-page sum, chart questions | Complete (local baseline) |
| 16 | Independent OCR/VLM proposals, confidence-aware routing, E5 agreement comparison | Complete (local baseline) |
| 17 | Source boxes, numeric/date/cross-page validation, CORD annotation IoU audit | Complete (local baseline) |
| 18 | Literal unsupported proposal detection and abstention measured on external receipts | Complete (local baseline) |
| 19 | Held-out confidence thresholds, review queue and evidence-preserving corrections | Complete (local baseline) |
| 20 | Experimental controlled texture anomaly models with real-receipt evaluation | Complete (local baseline) |
| 21 | Native/OCR and OCR/VLM routing, measured latency/coverage | Complete (local baseline) |
| 22 | Versioned VERIDOC-Bench component index incl. clean/noisy, scanned, handwriting, multilingual, tables and multi-page documents | Complete (local baseline) |
| 23 | Licensed CORD validation/test and ChartQA validation/test downloaded, pinned and evaluated | Complete (local baseline) |
| 24 | Matched clean, blur, noise, low-resolution and rotation experiments on actual CORD test receipts | Complete (local baseline) |
| 25 | E0–E8 matched external receipt pilot, paired statistics, synthetic comparisons and failure analysis | Complete (local baseline) |
| 26 | Actual offline MLflow SQLite tracking and registered model versions, integrity registry | Complete |
| 27 | 45 local tests, security review and remediation, guarded CLI, pinned CI, tested wheel | Complete (local baseline; hosted CI verification tracked in STATUS.md) |
| 28 | Final technical report, research manuscript, PDFs, architecture, reproduction and security guides | Complete (local baseline; no peer review claimed) |

## Explicit scope limits

The phase 1–28 local baseline cycle is implemented and evaluated. Large-scale or production claims require broader real documents, complex reading-order/layout validation, diverse natural handwritten sentences, comprehensive multilingual corpora, chart semantics, merged-cell and external table benchmarks, open-ended semantic hallucination assessment, and independent validation of confidence and tamper indicators. ChartQA accuracy is low and TrOCR digit-line accuracy is limited. The real/synthetic classifier is selective and has incomplete coverage. Negative findings are preserved. The project uses pretrained models for inference, no expensive training. Further fine-tuning, GPU-enabled inference and hosted CI/deployment require separate resources or a configured remote. The dependency audit retains one unfixed Pillow advisory outside the used ImageMath paths; see SECURITY.md.

User authorized up to 2 GB of model/data/package downloads. Actual pinned resource payload is recorded in results/download-budget.json, with Python dependencies isolated in .venv.
