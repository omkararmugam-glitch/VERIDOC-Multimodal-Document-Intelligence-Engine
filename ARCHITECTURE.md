# Architecture

## Runtime pipeline

~~~mermaid
flowchart TD
    A[CLI and profile supervisor] --> B[Bounded PDF or image ingestion]
    B --> C[Native text or rendered page]
    C --> D[Quality and orientation analysis]
    D --> E[Native text, Windows OCR, RapidOCR or TrOCR]
    E --> F[Layout, tables and document classification]
    F --> G[Field classifier or receipt ranker]
    G --> H{Confidence threshold}
    H -->|Sufficient| I[Evidence and numeric validation]
    H -->|Uncertain| J[Optional local SmolVLM proposal]
    J --> I
    I --> K{Literal support available}
    K -->|Yes| L[Page and bounding-box evidence]
    K -->|No| M[Abstention and review queue]
    L --> N[JSON, CSV, Markdown, extractive QA]
    M --> O[Human correction and review history]
    N --> P[Experiment outputs and MLflow]
~~~

## Implementation modules

| Component | Implementation |
|---|---|
| CLI and process supervision | veridoc/cli.py, veridoc/worker.py |
| Bounded loading, quality, OCR routing and QA | veridoc/core.py, veridoc/security.py |
| OCR adapters | veridoc/windows_ocr.ps1, veridoc/rapid_ocr.py, veridoc/handwriting.py |
| Geometric and pretrained table analysis | veridoc/layout.py, veridoc/table_model.py |
| Classification and extraction | veridoc/document_model.py, veridoc/field_model.py, veridoc/external_experiment.py |
| Vision and fusion | veridoc/vision.py, veridoc/fusion.py |
| Evidence and human review | veridoc/core.py, veridoc/review.py |
| Controlled tamper indicators | veridoc/tamper.py, veridoc/texture_model.py |
| Evaluation and robustness | veridoc/benchmark.py, veridoc/geometry_experiment.py, veridoc/external_experiment.py, veridoc/robustness.py |
| Local versioning | veridoc/registry.py, veridoc/mlflow_tracking.py |
| Tests and release | tests/, scripts/check_release.py, .github/workflows/tests.yml |

## Evidence and resources

Page coordinates are in rendered image pixels unless an explicitly marked native PDF table uses points. A rotated OCR view is mapped back to source coordinates. Recognition scores, field-label confidence and receipt ranking scores have differing meanings; none is a universal probability of document correctness.

The supervisor monitors worker and descendant process RSS and elapsed time. Profile file-size, rendered-pixel, page-count, text-line and batch limits apply before or during processing. Native OCR subprocesses have timeouts. Large model loading is lazy and local. The monitoring boundary is a best-effort local control, with documented limitations in SECURITY.md.

## Storage

- configs/profiles.json is the workspace configuration. The packaged profile is a matching default for wheel installations.
- datasets/ contains component manifests, synthetic fixtures and separately provisioned external parquet files.
- models/ contains portable JSON classifiers and local checkpoint folders with SHA-256 provenance.
- results/ contains raw measured runs and exported outputs.
- tracking/mlflow.db is the offline SQLite tracking database; training artifacts and checkpoints are registered by version.
- dist/ contains the locally tested software wheel.
