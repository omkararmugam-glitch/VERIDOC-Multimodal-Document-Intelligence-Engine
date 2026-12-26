# VERIDOC status

Updated 2026-12-25.

## Completed and verified
- Workspace initialized from supplied specification; no pre-existing source or progress files.
- Hardware: RTX 5050 Laptop GPU, 8151 MiB VRAM, driver 621.24; 15.21 GiB RAM; 32 CPU threads; Python 3.12.10; PyTorch 2.6.0 CPU-only. Windows OCR English language support verified. No Tesseract executable, OpenCV or MLflow installed.
- Profiles, bounded PDF/image rendering, native text and Windows OCR, quality scoring, preliminary preprocessing, rule-based classification and extraction, evidence and conflict validation, extractive QA, JSON/CSV/Markdown export.
- Integration tests: 5 passed in 1.57 seconds (PDF cross-page evidence, evidence mutation, size limits, real OCR, edit distance and abstention).
- E0-E2 smoke (4 images, 12 recognitions) and laptop (12 images, 36 recognitions) finished. Raw records in results/benchmark-*.json; manifests and SHA-256 hashes in datasets/veridoc-bench-v1.
- Adaptive processing did not improve raw OCR in this exploratory dataset.

## Next action
Review full paper methodologies and numeric results, expand independent benchmark templates and complete quality assessment (skew and complexity), then proceed to layout. PLAN.md details all incomplete phases. Model downloads/GPU-enabled dependencies and MLflow remain deferred pending authorization or resource availability. No external datasets acquired.

## Remaining
Full 28-phase scope is incomplete. Handwriting, multilingual OCR, chart reasoning, VLM, fusion, calibration, tampering, external benchmarks, full ablations, model tracking and CI remain pending. Current technical report is an interim audit and measured baseline.

## 2026-12-26 — supervised field model v1
- Trained a CPU multinomial logistic regression model with character n-grams, label words and value-type features. Model weights exported as JSON, no pickle or downloaded model.
- 52 synthetic invoice images across 9 disjoint template groups (32 train, 8 calibration, 12 test). All 52 image hashes verified. Training and calibration use generated clean text; test uses real Windows OCR on rendered images.
- Held-out temperature calibration and a calibration-selected confidence threshold of 0.66. Test exact field precision 100%, recall 88.89%, F1 94.12% (32 TP, 0 FP, 4 FN). All 4 missing invoice IDs were queued for review.
- 6 integration tests passed in 1.73 seconds; verified CLI extraction and review. Model runs with the optional --model argument.
- Next: broaden beyond synthetic invoice templates, add real licensed documents and OCR corruption to training/calibration, verify quality and confidence across domains, then implement layout and multimodal model integration.
 
## 2026-12-26 — geometry, routing, review, and local handwriting
- Added sampled skew assessment, foreground density, two-column ordering, auto deskew with back-projected bounding boxes, ruled table extraction, pixel chart mark detection, local texture anomaly indicators and ISO date/arithmetic checks.
- Added explicit installed-language OCR selection (en-US verified), evidence-preserving review correction, recognition-view agreement, optional local-only vision checkpoint adapter, research CLI and Windows CI workflow.
- New geometry corpus: 6 PDFs (3 native, 3 image-only), 5 rotated images; 11/11 hashes verified.
- Geometry experiments: row-major ordering error 66.67%, two-column error 0%; evidence verifier caught 32/32 injected corruptions, 0 clean issues; native/OCR routing 0.4061 s vs fixed OCR 0.7268 s, equal order error. Deskew raw and auto CER 1.1765%.
- Two-view agreement experiment: single and agreement both 94.12% F1, 4 review candidates, latency 0.5969 vs 1.1923 s/document. No advantage from double OCR.
- Local bundled sklearn handwriting digits baseline: 1,347 training and 450 test samples, 96.22% top-1 accuracy, 0.0324 s fit. Isolated digit only. First held-out sample was misclassified as 7 instead of 3, confidence 0.367, and now abstains under the 0.5 heuristic.
- No downloads: user selected existing local dependencies only. No VLM weights, external document datasets or MLflow available. Remaining phases partially complete or blocked as enumerated in PLAN.md.

## Verification and perception audit
- 15 integration tests passed in 1.61 seconds before the perception CLI addition; final rerun recorded below.
- Eight synthetic document-type images: 6/8 correct (75% accuracy); misses are an invoice without the word invoice and a research note without the abstract/reference pair.
- Three simple colored bar charts: 3/3 exact pixel-height sequences. Four artificial noise patches detected in four texture images; no alert in four clean texture images. These controlled cases do not establish authentic-document tampering accuracy.
- Reports: results/perception-audit.json, results/performance.png, PAPER_DRAFT.md. All remaining phase acceptance gaps listed in PLAN.md.
Final verification: 15/15 tests passed in 1.74 seconds; 98 files matched SHA-256 across five benchmark manifests. Performance PNG and paper draft verified present.

## 2026-12-27 — broader model training and registry
- New 90-image multi-domain synthetic benchmark, 54 train / 12 calibration / 24 test, covering six document types. Verified all 188 files across six dataset manifests.
- Trained text-only and text+geometry document classifiers plus expanded 15-class field label model (14 target labels and other). Classification 24/24, keyword baseline 8/24; base field F1 87.50%. New domain-conditioned model achieved 89.09% F1, 98% precision, 81.67% recall, 49 exact matches, one false positive, 11 missing; eight review candidates. Paired F1 delta interval [0, 0.03881]. Reused test documents, so exploratory.
- CLI supports simultaneous document and field models, domain-conditioned extraction, extractive summary and chart-mark QA with explicit pixel evidence. Existing v1 models retained.
- Added local SHA-256 model/evaluation registry for six artifacts and six manifests. Verified all registry entries. MLflow unavailable under existing-dependencies-only constraint.
- Verified primary-paper quantitative results for LayoutLMv3, Donut, TrOCR, PubTables-1M, DocVQA, ChartQA and Florence-2; see RESEARCH.md.
- 18 integration tests passed in 2.19 seconds. Actual CLI form extraction, registry and consolidated research report verified. No model or dataset downloads performed.
- Remaining: arbitrary orientation detection, real-domain/complex layout, chart semantics and table scoring, broader handwriting and multilingual OCR, pretrained VLM and independent multimodal fusion, external corpora and MLflow. PLAN.md retains precise scope.

## Cardinal orientation follow-up
- Optional orient mode examines four cardinal views, scores recognized labels and words, and maps bounding boxes back to the input image while preserving corrected reading order. OCR images are bounded to 2500 pixels per side and evidence coordinates rescaled when necessary.
- Four independently rendered rotations: raw OCR mean CER 70.0%, orientation mode 0.0%, 4/4 correct rotations. Mean 0.494 s vs 1.846 s/document. Results: results/orientation-experiment.json. This is a single-template pilot; the mode costs four OCR calls and is opt-in.
- Final tests: 19 passed in 3.97 seconds. Multi-domain performance figure: results/multidomain-performance.png.
Final integrity verification: 19 registry checks passed; 192 dataset files verified across seven manifests.

## Authorized local pretrained and external research cycle — phases 1–26
User explicitly authorized up to 2 GB model/data/dependency downloads. Installed in .venv: MLflow-skinny 3.19.0, SQLite support, torchvision CPU and SentencePiece, RapidOCR ONNX 1.4.4. Global PyTorch remains CPU-only. Downloaded and hash-pinned SmolVLM-256M-Instruct (Apache-2.0), Microsoft TrOCR-small-handwritten (official model card; license unspecified on HF metadata), Table Transformer structure recognition v1.1 all (MIT), CORD v2 validation/test (CC BY 4.0), ChartQA validation/test (GPL-3.0 per dataset card). Payload 1,476,125,470 bytes plus approximately 75 MB package payload, within authorized 2 GB. No paid/cloud execution.

- SmolVLM actual CPU CLI read 123.45 from a local invoice. CORD/ChartQA external runs used actual VLM inference, frozen model, explicit evidence status. TrOCR loaded official weight-only checkpoint with hash verification, model reported missing encoder pooler keys, and produced six handwritten digit-line predictions: 33.33% exact accuracy, CER 16.67%; segmented a two-line page with bounds. RapidOCR multilingual printed sample CER 1.67% across Indonesian, Spanish and French fixtures.
- CORD: 16 validation receipts fit, eight separate validation receipts select threshold; 12 test receipts. Windows OCR E8 exact 16.67%; RapidOCR E8 exact 91.67%, coverage 91.67%, accepted accuracy 100%, no unsupported literal amounts. E3 RapidOCR exact 100%, E4 SmolVLM 58.33%, E5/E6 58.33%, E7 91.67% (one unsupported), E8 91.67% (one abstention). E8 latency 0.7515 s estimated via sum of measured components, E4 1.2307 s excluding load. E0/E1/E2 simple same-line keyword baseline 0%; this is a weak baseline, not general OCR accuracy. ChartQA first six queries exact 16.67%; negative result.
- CORD actual source evidence: 9/11 accepted boxes IoU >=0.5, mean IoU 0.749. Paired E8−E3 accuracy bootstrap interval [-0.25,0]. E8 sacrifices one correct OCR result for selective review. Actual CORD external robustness raw ranker: clean 12/12, blur 9/12, noise 6/12, low resolution 9/12, rotation 8/12.
- Real/synthetic classification v2: 86 train, 20 calibration, 48 test. Overall 64.58% accuracy including unknown class, coverage 60.42%, real receipt/chart accuracy 83.33% (receipt 12/12, chart 8/12). Existing synthetic classifier preserved. Actual real sample split assignments saved.
- Table Transformer six synthetic ruled/borderless tables: topology 5/6, target-cell recall 100%, exact-cell precision 96.67%, F1 98.31%, mean 0.495 s; RapidOCR geometric grid 3/3 exact topology and all 29 cells. External ChartQA and semantic chart reasoning remain limited.
- Texture heuristic flagged 10/12 original and 10/12 injected CORD receipts; learned texture indicator trained 12, calibrated 4 validation receipts, tested on distinct 12 receipts: 0/12 original alerts, 12/12 injected alerts, 12/12 localized. Artificial noise patches only, no claim of general authenticity.
- Cross-page QA benchmark: 3 multi-page PDFs, 3/3 exact sums with page evidence. Benchmark components indexed in datasets/VERIDOC-Bench.json.
- Local MLflow SQLite backend and model registry implemented, tested, and synchronized to recorded actual experiments. JSON model versions point to artifacts; pretrained versions reference verified local checkpoint folders. 
- Phases 1–26 complete as locally implemented and measured baselines; PLAN.md enumerates remaining research limitations and phases 27–28 beyond current scope.
Final verification: 24/24 integration tests passed in 13.67 seconds, 221 dataset files across 13 components and all pretrained checkpoint files passed SHA-256 checks, MLflow has 29 runs and 13 registered model versions, all registered run references verified.

## Phases 27 and 28 — final local release
- Implemented bounded and guarded CLI, safe CSV/Markdown exports, safe JSON/manifest loading, classifier artifact validation, PDF coordinate correction, and pinned resource download accounting. Added 18 security regression cases; final suite 42/42 passed after patched dependencies, isolated installed-wheel extraction passed.
- Dependency advisory scan initially reported 112 entries in eight packages, plus 25 entries in separate PyTorch base-version scan. Updated project-local dependencies and CPU PyTorch. Final scan across 124 pinned distributions (CPU suffix normalized for advisory matching) has one unfixed Pillow ImageMath advisory; VERIDOC does not call affected operations. Static scan recorded zero high, six medium local-checkpoint alerts, twelve low alerts; triage in SECURITY.md. No global Python removals. Windows blocked PyArrow 27; advisory-fixed 23.0.1 verified.
- Local integrity: 221 dataset files, 25 pretrained files, 33 registry checks, 29 MLflow runs, 13 registered models. Pinned Windows GitHub Actions workflow and local equivalent verified. No .git or remote exists; hosted CI was not executed.
- Final technical report and research manuscript rewritten with external E0–E8 data, caveats and references; searchable PDF copies and measured figure generated. README, architecture, reproducibility, security guide and package wheel are available. Phase 27 and 28 local baseline work complete; no peer-reviewed publication or production security certification claimed.

## Follow-up engineering and independent evaluation
- Frozen CORD ranker on 83 previously unused eligible official test receipts: 68/83 exact (81.93%); evidence-routed policy 56/83 exact (67.47%), coverage 62/83 (74.70%), accepted accuracy 56/62 (90.32%). Paired routed-minus-ranker accuracy interval [-0.229,-0.072]. Routing is less accurate on this larger subset; abstention improves accepted accuracy relative to full-coverage ranker.
- ChartQA: 12 distinct validation images and 36 new distinct test images, balanced human/generated questions. No validation/test image overlap. OCR-context prompt selected on validation; test normalized exact 33.33% vs 8.33% baseline and 5%-relaxed 38.89% vs 11.11%. CLI chartqa uses OCR context by default, preserving unverified proposal status.
- Pinned CATMuS English handwriting data (CC BY 4.0): 15 lines from training letter shard for method selection, 12 historical and 30 modern official test lines. Contrast normalization and four-beam decoding selected on calibration reduced test CER from 49.65% to 13.54%, WER 88.60% to 38.30%, exact 4/42. Default line handwriting method updated; explicit greedy remains available.
- Forty new held-out digit composites: isolated-digit segmentation approach 70% candidate exact vs 27.5% TrOCR, CER 8.13% vs 41.25%; 70% accepted coverage and 85.71% accepted accuracy. CLI handwriting --digits exposes the specialized method.
- 15 benchmark manifests, 265 hashed files, 25 pretrained files, 35 registry checks, 33 MLflow runs, 13 registered models. Initial repository commit 9ca3415 pushed to main at https://github.com/omkararmugam-glitch/VERIDOC-Multimodal-Document-Intelligence-Engine. Initial hosted job passed dependency installation and reached local test/build but wheel build failed because setuptools was absent; the next workflow explicitly installs setuptools and updates pip.
- Pillow advisory upstream remains unfixed; see SECURITY.md. Paper manuscript and PDF intentionally unchanged and excluded from Git as requested.
Follow-up local release verification: 45/45 tests passed in 14.96 seconds; wheel build and installed-target extraction passed.

Hosted CI verified: GitHub Actions run 51966637660 for commit 42b8835 completed successfully, including dependency installation, tests, wheel build, installed-package smoke and the dependency audit with the documented Pillow exception. https://github.com/omkararmugam-glitch/VERIDOC-Multimodal-Document-Intelligence-Engine/actions/runs/51966637660
