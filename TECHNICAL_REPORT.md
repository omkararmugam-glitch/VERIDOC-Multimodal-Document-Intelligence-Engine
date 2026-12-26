# VERIDOC final technical report

**Evidence-grounded and resource-adaptive multimodal document intelligence**

## Executive summary

VERIDOC is a functional local document-intelligence research framework with a modular terminal interface, resource profiles, OCR and native PDF extraction, pretrained visual and handwriting models, document classification, structured extraction, page and bounding-box evidence, selective review, controlled tamper experiments and offline research tracking.

All 28 phases have been implemented and evaluated at the scoped laptop baseline level. The software release has passed local security regression tests, package build and installed-wheel verification. Hosted CI requires a Git repository and remote execution, and the research manuscript has not been peer-reviewed.

## 1. Environment and architecture

The original experiments ran on Windows 11 with Python 3.12.10, 32 logical CPU threads, 15.21 GiB RAM and an RTX 5050 Laptop GPU with 8151 MiB VRAM. CPU inference was used throughout. The final local security-remediated environment uses PyTorch 2.13.0+cpu and Transformers 5.27.1; historical results were generated before these upgrades and retained unchanged. The final integration suite includes actual pretrained-model smoke inference.

The CLI supervises workers with profile-specific memory and time limits, reads bounded documents and chooses native PDF text or recognized image text. Layout and quality analysis retain rendered-page geometry. Extraction can use the trained canonical field classifier or CORD-specific total ranker. Independent visual proposals may be requested through SmolVLM. Evidence-supported output and uncertain review items remain visible. See ARCHITECTURE.md.

## 2. Datasets and model artifacts

The benchmark contains 13 component manifests and 221 hash-verified files, including synthetic images/PDFs and external parquet files. Coverage includes noisy, scanned, rotated, multilingual, handwritten, table and multi-page examples. Licensed CORD v2 and ChartQA validation/test datasets are pinned. The pretrained SmolVLM, TrOCR and Table Transformer checkpoints contain 25 verified files in three manifests. Lightweight trained artifacts cover invoice and multidomain extraction, synthetic and mixed real classification, digit recognition, receipt total ranking and texture detection.

Source licenses, dataset split assignments, raw predictions, checkpoint revisions and the benchmark index are retained in RESEARCH.md and datasets/VERIDOC-Bench.json. The authorized checkpoint/dataset payload was 1.476 GB, with project dependencies and security updates also provisioned within the approved 2 GB overall budget.

## 3. Core evaluation

| Experiment | Measured outcome |
|---|---:|
| Synthetic raw OCR / adaptive OCR CER | 5.73% / 9.64% |
| Cardinal orientation correction | 4/4, 0% CER in one template pilot |
| Invoice field extraction | 94.12% exact key/value F1 |
| Multidomain base / domain-gated field extraction | 87.50% / 89.09% F1 |
| Domain-gated precision / recall | 98.00% / 81.67% |
| Real receipt/chart classifier | 83.33% accuracy on 24 real samples |
| Mixed eight-category classifier | 64.58% accuracy, 60.42% coverage |
| Native/OCR routing (6 generated PDFs) | 0.406 s vs 0.727 s forced OCR |
| TrOCR six composite digit lines | 33.33% exact, 16.67% CER |
| Three multilingual printed fixtures | 1.67% mean CER |
| Table Transformer six synthetic tables | 98.31% exact-cell F1, 5/6 exact topology |
| ChartQA six test queries | 16.67% exact |
| Cross-page numeric QA | 3/3 exact sums |

Results indicate that preprocessing and multiple OCR views do not invariably improve quality. Larger independent samples are necessary to characterize generalization.

## 4. Evidence-grounded external receipt study

The CORD pilot used 16 official validation receipts for fitting, eight for threshold selection and 12 distinct official test receipts. Models and policies were held fixed for matched evaluation. Numeric totals were normalized to digits for this narrow task.

| EID | Policy | Exact match | Coverage | Unsupported among accepted | Component s |
|---|---|---:|---:|---:|---:|
| E0 | Raw keyword | 0% | 0% | — | 0.443 |
| E1 | Fixed preprocessing | 0% | 0% | — | 0.549 |
| E2 | Adaptive preprocessing | 0% | 0% | — | 0.525 |
| E3 | OCR/layout ranker | 100% | 100% | 0% | 0.443 |
| E4 | SmolVLM proposal | 58.33% | 83.33% | 30% | 1.231 |
| E5 | Agreement | 58.33% | 58.33% | 0% | 1.674 |
| E6 | Literal evidence | 58.33% | 58.33% | 0% | 1.674 |
| E7 | Confidence routing | 91.67% | 100% | 8.33% | 0.751 |
| E8 | Evidence and abstention | 91.67% | 91.67% | 0% | 0.751 |

![Measured ablation and robustness figure](results/final-ablation.png)

The first three methods are intentionally weak same-line extraction rules and have zero coverage on the selected receipt subset. This is a rule-level result, not an OCR error rate. E8 has 11 correct accepted outputs and one abstention. E3 is more accurate and faster on this subset. The paired E8−E3 accuracy bootstrap interval is [−0.25, 0]. E8 removes E7's one unsupported value. The literal OCR-support test does not establish semantic correctness.

Nine of 11 accepted E8 boxes overlap the annotated total box at IoU ≥0.5; mean accepted IoU is 0.749. Latencies are sums of measured components and exclude one-time model loading. The Windows OCR E8 policy achieved 16.67% exact match versus 91.67% using RapidOCR.

## 5. Robustness, selective review and tampering

Frozen CORD ranker accuracy under matched distortions was 100% clean, 75% blur, 50% noise, 75% low-resolution and 66.67% rotation. Thresholded acceptance fell under distortions. The trained texture indicator localized all 12 injected artificial noise patches in separate test receipts, with zero alerts on their original counterparts. The preceding heuristic alerted on 10/12 originals and 10/12 modified receipts. The learned result applies to the controlled perturbation only. No document authenticity verdict is produced.

Human review records candidate values, source lines, confidence, decisions and corrections. A correction must be supported by evidence; broader manual review time savings were not measured.

## 6. Research tracking and reproducibility

The offline MLflow SQLite registry contains 29 measured runs and 13 registered models. Model, evaluation and dataset registry integrity checks passed (33 checks). All dataset and checkpoint hashes were verified. Model versions refer to local trained JSON artifacts or pinned pretrained checkpoints. Results and raw predictions are retained in results/ and models/, with the manifest index in datasets/VERIDOC-Bench.json. The exact patched dependency closure is requirements-lock.txt. Historical metrics remain identified with their recorded environment.

## 7. Release and security verification

The local integration and security regression suite passed 42 tests. Static analysis identified no high-severity findings. All medium static findings are reviewed local pretrained-loading calls; lower findings are documented in SECURITY.md. The project dependency audit initially found 112 advisory entries in eight packages, and 25 entries in a separate PyTorch base-version audit. After project-local updates the final upstream advisory scan reports one unresolved Pillow ImageMath advisory, with no matching operations in the code and no published fixed release.

Security fixes include bounded inputs and JSON, worker RSS/time supervision, artifact path containment, checkpoint verification, inert CSV/Markdown output, source-aware QA checks, batch collision prevention and pinned resource download accounting. The wheel built successfully and extracted a generated invoice from an installed target outside the repository. The Windows GitHub Actions workflow is pinned and least privilege; hosted execution remains unverified because no Git repository/remote is configured. See SECURITY.md, results/security/local-release-check.log and results/security/integrity.json.

## 8. Deliverables and next research work

- Python source and CLI, tested software wheel under dist/.
- README, architecture and reproducibility instructions.
- Versioned benchmark manifest, generated fixtures, licensed external dataset manifests and pinned model manifests.
- Raw experimental results, performance figures, local registry and MLflow database.
- Comprehensive phase checklist, security audit and final research manuscript.

The local research baseline is complete. Limitations include small convenience samples, synthetic template reuse, chart/handwriting error rates, incomplete complex-layout evaluation and general semantic verification. Further large-scale validation, natural handwriting datasets, merged-cell tables, stronger chart reasoning, independent reliability testing and peer review remain scientific research directions. Remote CI requires a configured hosted repository.
