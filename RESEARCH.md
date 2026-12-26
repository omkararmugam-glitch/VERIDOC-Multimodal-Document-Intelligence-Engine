# Research registry

## Hypotheses
A: adaptive preprocessing improves OCR error rates under matched distortions.
B: complexity/resource routing reduces latency at a given quality.
C: calibrated agreement increases extraction reliability.
D: source evidence checks reduce unsupported accepted claims.
E: ranked review reduces manual workload at a given residual error rate.

## Verified primary references (abstract-level review)
- [LayoutLMv3](https://arxiv.org/abs/2204.08387): unified text/image masking and word-patch alignment. Authors report broad document task improvements; requires a pretrained checkpoint.
- [Donut](https://arxiv.org/abs/2111.15664): OCR-free document transformer addresses OCR error propagation; task-specific training and weights needed.
- [TrOCR](https://arxiv.org/abs/2109.10282): image encoder plus text decoder; authors report gains on printed, handwritten and scene text. Requires recognition model and appropriate line segmentation.
- [PubTables-1M](https://arxiv.org/abs/2110.00061): nearly one million scientific tables, canonicalized structure annotations; domain coverage is limited to the corpus.
- [DocVQA](https://arxiv.org/abs/2007.00398): 50,000 questions, over 12,000 images, reported human accuracy 94.36%; structural reasoning remains challenging.
- [ChartQA](https://arxiv.org/abs/2203.10244): 9.6K human-written and 23.1K generated questions; visual and arithmetic reasoning are challenging.
- [Florence-2](https://arxiv.org/abs/2311.06242): prompt-driven vision tasks using sequence-to-sequence training on large-scale annotations.
- [OmniDocBench](https://arxiv.org/abs/2412.07626): nine document types, fine-grained layout and attribute annotations.
- [olmOCR 2](https://arxiv.org/abs/2510.19817): verification rewards for a seven-billion-parameter OCR model; full-weight inference exceeds current available memory.

Numerical model comparisons, training costs and full-text methodological review remain pending. Published scores will not be treated as VERIDOC measurements.

## Protocol
Fixed synthetic images, seed 2026, identical OCR backend across E0 (raw), E1 (fixed) and E2 (adaptive). Character and word edit rates per document, macro averaged; wall-clock includes recognition subprocess startup. Paired bootstrap over documents, 2,000 resamples. One invoice template: exploratory test only, no training or claims of generalization. E3-E8 pending.
## Actual experiment outcomes (2026-12-25)

| Profile | Run | Mean CER | Mean WER | Mean latency (s) |
|---|---|---:|---:|---:|
| smoke | E0 | 0.0703125 | 0.15 | 0.6043 |
| smoke | E1 | 0.21875 | 0.30 | 0.5941 |
| smoke | E2 | 0.1328125 | 0.20 | 0.6354 |
| laptop | E0 | 0.0572917 | 0.166667 | 0.5379 |
| laptop | E1 | 0.2395833 | 0.30 | 0.5750 |
| laptop | E2 | 0.0963542 | 0.183333 | 0.5596 |

Laptop paired CER delta E2-E0 = +0.0390625, bootstrap 95% interval [-0.0052083, 0.0963542]. Smoke delta +0.0625, interval [0, 0.1875]. Smoke samples overlap laptop samples by design and are not independent validation. Raw OCR had the lowest mean error in both runs. Hypothesis A remains unsupported; the small same-template dataset does not establish general performance.

## Supervised field extraction pilot (2026-12-26)
Preliminary phase-14/19 experiment, distinct from E3-E8. Four classes (invoice id, date, total, other), character/word n-grams and value-type features. Logistic regression trained on 128 clean generated candidates, calibrated on 32 candidates from different templates. Test: 12 rendered invoices, 48 actual OCR candidates, three held-out templates; 36 target fields. Temperature 0.388878 and threshold 0.66 selected on calibration only. Exact key/value precision 1.0, recall 0.888889, F1 0.941176, 32 TP, 0 FP, 4 FN. Test candidate ECE 0.054536; label confidence measures field classification, not OCR correctness. All four missing fields were correct candidate labels queued for review, because confidence was below threshold. Training and generation 0.3784 seconds, evaluation 7.9817 seconds. Exact training-alias lookup baseline F1 0 because test labels are deliberately novel; this is a limited comparison and does not establish superiority to stronger heuristic or pretrained systems. Dataset synthetic and small, no external validity established. Results and predictions: models/field-model-evaluation.json. Manifest: datasets/field-model-v1/manifest.json.

## Geometry, routing and verification pilots (2026-12-26)
E3 approximate layout-aware ordering: six synthetic two-column PDF documents, 3 native and 3 rendered scans. Row-major sequence error 0.6667, column order 0.0 across both routes. E6 verification: 32/32 injected unsupported suffix corruptions detected, 0 issues on clean accepted outputs; this evaluates literal support, not semantic hallucination. E7 native/OCR router: 0.4061005 s vs forced OCR 0.7267743 s average with equal sequence error 0.0. Review pilot: four of 48 OCR candidates queued, four correct field predictions recovered by potential human acceptance. Deskew test: five angles -8,-4,0,4,8; all correction angles recovered, mean CER 0.0117647 for raw and auto. Negative deskew result retained. Results: results/geometry-experiments.json; 11 manifest hashes verified.

## Two-view fusion pilot
Same held-out 12 invoice images as field-model experiment, same frozen classifier and selection threshold. Single raw OCR versus raw + adaptive OCR with agreement required. Both precision 1.0, recall 0.888889, F1 0.941176 (32 TP, 0 FP, 4 FN). Mean latency 0.596864 s single, 1.192256 s agreement. Four review candidates in each case. No measured benefit, doubled latency. Same OCR backend in each view, not independent multimodal fusion or full E5. results/fusion-experiment.json preserves predictions.

## Isolated handwriting pilot
Bundled scikit-learn load_digits, whose included description attributes images to the UCI optical handwritten digit dataset test subset. 1,797 total; random stratified 1,347 train / 450 test split, seed 2026, writer IDs unavailable. Multinomial logistic regression achieved 96.2222% top-1 accuracy on 8x8 vectors, 0.0324 s fit. First held-out image truth 3, CLI candidate 7 with 0.367 score; heuristic 0.5 threshold abstains. This is an OCR-free digit classification baseline, not E4 general document extraction. Dataset description and digest, indices and per-class evaluation saved. No new data downloaded.

## Perception audit
Eight synthetic document images, class labels independently assigned by document purpose; rule classifier 6/8 accuracy (75%). Three synthetic rectangular colored-bar charts, measured pixel heights match rendered truth in 3/3. Four generated texture backgrounds with an injected high-variance 32x32 patch, all four flagged; zero of four clean synthetic backgrounds flagged. These are tiny controlled examples of structural measurement and anomaly detection, not real-document authenticity or chart reasoning benchmarks. Raw records and predictions in results/perception-audit.json, manifest in datasets/perception-v1.

## Full-paper result checks (primary sources)
- LayoutLMv3, Table 1: base model 133M parameters; FUNSD 90.29 F1, CORD 96.56 F1, RVL-CDIP 95.44 accuracy and DocVQA 78.76 ANLS (all scaled by 100 in paper). The paper uses supervised fine-tuning and OCR/spatial inputs. Separate benchmark splits and data volumes preclude comparing these directly to our synthetic field scores. [Paper](https://arxiv.org/pdf/2204.08387)
- Donut, Tables 2–3 and Appendix A.4: CORD field F1 84.1, tree-edit accuracy 90.9 and latency 1.2 s; DocVQA ANLS 67.5 with 176M parameters. The authors report about half an hour of fine-tuning on one A100 at 1280×960 for CORD/Ticket, while larger inputs and corpora demand far more compute. Resolution and deployment are major factors. [Paper](https://arxiv.org/pdf/2111.15664)
- TrOCR, Tables 4–5: 62M small, 334M base and 558M large models achieve IAM CER of 4.22%, 3.42%, and 2.89%, respectively. The small model processes 8.37 sentences/s in the authors’ evaluation. These are line recognition results using synthetic pre-training and IAM fine-tuning; line segmentation and checkpoint availability matter for deployment. [Paper](https://arxiv.org/pdf/2109.10282)
- PubTables-1M, Table 4: canonical DETR results on all tables include GriTS topology 0.9845, content 0.9846 and location 0.9781. Exact content accuracy 0.8138 shows why partial structural metrics and whole-table correctness should both be reported. The scientific-table domain differs from invoice and form tables. [Paper](https://arxiv.org/pdf/2110.00061)
- DocVQA: human performance is 94.36% exact-answer accuracy. The original BERT baseline fine-tuning uses two GTX 1080 Ti GPUs, two epochs and batch size 32. It serializes OCR tokens for span-based QA; visual layout and answers not in OCR text remain challenges. [Paper](https://openaccess.thecvf.com/content/WACV2021/papers/Mathew_DocVQA_A_Dataset_for_VQA_on_Document_Images_WACV_2021_paper.pdf)
- ChartQA, Table 6: VisionTaPas overall accuracy 45.52%; pretrained VL-T5 51.84%. Human-written questions and nested operations remain difficult; chart perception and arithmetic reasoning need separate evaluation. [Paper](https://arxiv.org/pdf/2203.10244)
- Florence-2: base has 230M parameters; large model reports 81.5 TextVQA accuracy without external OCR. Prompted visual tasks benefit from unified pretraining at large scale; TextVQA performance cannot establish document extraction reliability. [Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Xiao_Florence-2_Advancing_a_Unified_Representation_for_a_Variety_of_Vision_CVPR_2024_paper.pdf)

At the initial literature-review stage no pretrained paper models had been downloaded. The later authorized checkpoint cycle below records actual inference and external evaluations. Both original and final environments use CPU-only PyTorch.

## Multi-domain corpus and routing (2026-12-27)
Original synthetic corpus of 90 images in six domains (invoice, finance, research, form, technical manual and unknown), 36 disjoint templates, train 54, calibration 12, test 24. Train uses known render text; calibration/test use Windows OCR, clean/blur balanced. Text-only and text+geometry logistic classifiers both achieved 24/24 accuracy and full coverage; keyword baseline 8/24. Fifteen field classes including other; base v2 exact extraction precision 94.23%, recall 81.67%, F1 87.50% (49 TP, 3 FP, 11 FN), ECE 0.102, 10 review candidates. Entire generation/training/evaluation took 19.15 s, ending process RSS 181.74 MiB (not peak). Reviewed model-specific domain routing as a separate exploratory comparison; schema only from training, temperature/threshold from 47 calibration candidates. Domain gate precision 98%, recall 81.67%, F1 89.09%, 49 TP, 1 FP, 11 FN, 8 review candidates. Paired bootstrap across 24 test documents with 5,000 resamples: F1 delta 95% interval [0, 0.03881]. Classification exact paired test: 16 gains, zero losses, p=0.00003052; synthetic templates contain strong lexical cues, and paired documents share templates, so inferential statistics are exploratory and do not establish real-domain significance. Same test corpus reused for routing and not independent confirmation. Layout did not improve text-only accuracy here. Artifacts: models/multidomain-evaluation.json, results/domain-experiment.json, datasets/multidomain-v1/manifest.json.

## Orientation experiment
Matched single-template images at 0, 90, 180 and 270 degrees. Four-cardinal-view OCR ranking selects the most structural labels and alphabetic words, preserving source bounding boxes. Raw mean CER 0.70, orientation mean CER 0.0, 4/4 corrections; average latency 0.493929 vs 1.846219 seconds. This confirms functionality on this synthetic template, with substantial overhead; no general orientation accuracy claim. results/orientation-experiment.json.

## Licensed external datasets and pretrained checkpoint cycle
Sources and pinned revisions:
- [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), revision 7f0115a4b758a71d6473b8d085751692da2fef98, CC BY 4.0, 100 validation and 100 test images downloaded, subsets used.
- [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA), revision b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5, GPL-3.0 per dataset card, validation and test parquet; six test queries for VLM QA, disjoint validation/test chart images for classifier.
- [SmolVLM 256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3, Apache-2.0, actual CPU inference.
- [TrOCR small handwritten](https://huggingface.co/microsoft/trocr-small-handwritten), revision b4648cfa171985a6745f37ddd637e98c0da958ac, official checkpoint, license unspecified on model card, local weight-only loading with SHA-256 verification.
- [Table Transformer](https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all), revision 7587a7ef111d9dcbf8ac695f1376ab7014340a0c, MIT, local CPU inference.
- [RapidOCR model licenses](https://rapidai.github.io/RapidOCRDocs/latest/en/model_licenses/), Apache-2.0, ONNX backend installed in project venv; packaged weights.
- [MLflow local tracking](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/), actual SQLite database and model registry, imported historical measured runs and new external runs.

The original receipt experiment used Windows OCR. E0-E2 simple keyword recognizer, E3 trained layout/context candidate ranker, E4 pretrained VLM, E5 agreement, E6 literal evidence requirement, E7 threshold routing, E8 threshold routing with evidence/abstention. Same 12 held-out CORD receipts for each. The second run uses RapidOCR with separately trained/calibrated ranker on the same 16+8 validation receipts. E0–E2 zero exact because key/value often appear in different detector blocks; deliberately simple baseline, not a general OCR score. E3 100%, E4 58.33%, E5/E6 58.33%, E7/E8 91.67%. E8 accepts 11/12 and all accepted normalized totals correct; E7 accepts all, one unsupported. E4 accepts 10, 3 unsupported by RapidOCR value evidence. E8 mean 0.7515 s versus E4 1.2307 s, component sums excluding one-time load; E3 0.4428 s faster and higher coverage on this small sample. Paired bootstrap E8 minus E3 exact accuracy interval [-0.25,0]. Verification reduces unsupported output but does not improve accuracy over E3. Evidence IoU threshold 0.5: 9/11 accepted boxes; mean 0.749. ChartQA exact/5%-relative accuracy 1/6. Windows and Rapid runs retained separately in results/external-experiment.json and results/external-rapid-experiment.json.

Robustness: frozen Rapid ranker on same 12 receipts, clean 100%, blur 75%, noise 50%, low resolution 75%, rotation 66.67%; threshold acceptance reduced coverage. Classification v2: 86 training,20 calibration,48 test documents; 64.58% overall, 83.33% real receipt/chart subset, 60.42% coverage. Table Transformer six synthetic tables 5/6 topology, cell recall 100%, precision 96.67%, F1 98.31% with mean 0.495 s. Three ruled grids exact cells 29/29. Chart relative marks tested, general ChartQA performance remains low. TrOCR six composited handwritten digit lines exact 2/6, CER 16.67%, 0.167 s mean; two-line page segmentation successful but transcription imperfect. Three printed Latin multilingual fixtures mean CER 1.67%.

Tamper experiment: heuristic texture outliers on CORD original and injected both 10/12 flagged. Trained block detector on 12 validation receipts, calibrated on four disjoint receipts, 12 test receipts original and modified with noise patch; zero original alerts, all 12 injected detected/localized. This is controlled modification detection, not authentication. Cross-page numeric QA 3/3 generated documents. All new reports are actual run outputs; no model training on externally held-out test receipts. External sample sizes and narrow targets preclude generalization. Pretrained vision loads use local files, explicit CPU threads, no remote code execution.

## Independent follow-up results
The frozen receipt model was evaluated on all 83 remaining eligible CORD test receipts, excluding all 12 initial pilot IDs. Raw ranker exact 81.93%, gated routed exact 67.47%, accepted accuracy 90.32%, coverage 74.70%; paired bootstrap routed-minus-ranker interval [-0.229,-0.072]. No retraining on test outcomes. ChartQA baseline and OCR-informed prompts selected on 12 validation images and compared on 36 distinct held-out images excluding prior test images; normalized exact 8.33% vs 33.33%, relaxed 11.11% vs 38.89%, no validation/test overlap. The OCR prompt increases latency (1.468 to 2.358 seconds per question).

New licensed corpus [CATMuS/modern](https://huggingface.co/datasets/CATMuS/modern), pinned revision a23ea5136db7512c1d9ef08698aac8335c3e3be0, CC BY 4.0, original file paths and local Windows-safe aliases in datasets/catmus-external/manifest.json. Three small English handwritten shards: one official training letter shard for calibration only (15 lines), distinct historical and modern test shards (12+30 lines). Greedy 49.65% CER, beam-only 50.89%, contrast+beam 13.54% on 42 lines; calibration selected contrast+beam. No fine-tuning. Exact 4/42 remains limited. Forty separated digit composites using previously unused held-out UCI digits: specialized segmentation 70% exact candidate vs TrOCR 27.5%, CER 8.13% vs 41.25%. Specialized review policy 70% coverage, 85.71% accepted accuracy. See results/natural-handwriting-experiment.json, results/digit-line-followup-experiment.json, results/independent-chartqa-experiment.json and results/independent-cord-experiment.json. The manuscript is intentionally unchanged.
