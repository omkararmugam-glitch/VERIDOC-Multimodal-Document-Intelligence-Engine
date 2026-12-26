# VERIDOC security audit and operating boundaries

## Scope and result

Local source review, static analysis, project dependency advisory scans, regression tests, package installation, worker supervision and artifact integrity verification were performed. The audit covers the Windows laptop research workflow. It does not certify the system for hostile multi-tenant deployment.

| Check | Verified result |
|---|---|
| Integration and security regression tests | 42 passed |
| Bandit source scan | 0 high, 6 medium, 12 low findings in the recorded scan |
| Initial dependency audit | 112 reported entries in eight packages; separate PyTorch base-version audit reported 25 entries |
| Final dependency audit | 1 advisory, 124 pinned project distributions; no skipped entries after CPU base-version mapping |
| Dataset integrity | 221 verified files across 13 manifests |
| Pretrained checkpoint integrity | 25 verified files across 3 manifests |
| Registry integrity | 33 verified checks; 29 MLflow runs and 13 registered models |
| Package build and isolated target install | Passed; native PDF extraction from installed wheel verified |
| Hosted CI/CD | Workflow configured, local equivalent passed; no Git repository or remote configured |

Scanner counts are reported entries, which can include aliases or duplicate descriptions. The audit is time-dependent. Raw scan results reside in results/security/.

## Source fixes

- Regular-file and byte limits, page/pixel/text limits, PDF raster-size checks and rejection of encrypted PDFs. Native text extraction excludes embedded image payloads. Rotated native PDF evidence boxes are mapped to rendered coordinates.
- CLI worker supervision checks elapsed time and aggregate descendant RSS, terminating the locally created process tree when limits are exceeded. Portable library callers are responsible for their own process isolation.
- JSON model and document loaders enforce byte bounds, reject non-finite values, validate source and field structures, and check classifier dimensions, vocabulary indexes and thresholds.
- Model/manifest path resolution rejects absolute or escaping paths. Checkpoint hashes are verified when manifests exist. The legacy TrOCR binary is limited to the official pinned revision and upstream hash, loaded with weights-only mode. Other pretrained loaders use safetensors, local files and disabled remote code.
- OCR subprocess arguments are fixed and file paths are passed as environment variables. Windows PowerShell uses its system executable path. Document content does not become a shell command.
- Spreadsheet formula prefixes are escaped in CSV using a literal text prefix and csv.writer escaping. JSON preserves the raw values. Markdown output uses a fence longer than any document-provided backtick sequence so OCR text cannot inject Markdown or HTML. Outputs are staged before individual atomic replacement; batches reject duplicate output basenames.
- Download destinations are confined to their declared directories. Transfer reservations count against the approved payload cap before requests begin. Model and dataset revisions and hashes are preserved.
- QA refuses unsupported fields when source pages or literal evidence are missing. Human corrections remain evidence-preserving.

## Dependency remediation

Project-local packages were updated without altering the inherited system Python installations. The post-remediation environment includes Pillow 13.0.0, PyArrow 23.0.1, PyTorch 2.13.0+cpu, torchvision 0.28.0+cpu, Transformers 5.27.1, pytest 9.2.0, pip 26.3.1, filelock 4.7.0, python-multipart 0.0.37, Starlette 1.11.2, FastAPI 0.168.5 and compatible SymPy. The initially selected PyArrow 27.0 wheel was blocked by Windows Application Control. PyArrow 23.0.1, the advisory-fixed minimum release, was installed and the receipt integration test passed. Global packages unrelated to VERIDOC still have resolver conflicts because the dev venv inherits installed libraries. The project-specific dependency closure is checked separately by scripts/freeze_project.py.

The final pip-audit input maps the local CPU wheel versions to their upstream public PyTorch release numbers only for advisory lookup. The exact installed versions, including CPU suffixes, remain in requirements-lock.txt.

### Residual advisory

CVE-2026-137940 affects Pillow 13.0.0 ImageMath integer divide/modulo with an extreme signed pixel value. The scanner reports no fixed release. VERIDOC does not import or invoke PIL.ImageMath, and its OCR preprocessing uses image conversion, filtering and NumPy/SciPy operations. The raw advisory remains in dependency-audit-final.json. Hosted CI contains one explicitly documented exception for this advisory; future scans should remove the exception when an upstream fix is available. This exception does not establish the absence of other risks.

Source: advisory data returned by [pip-audit](https://github.com/pypa/pip-audit) (PyPI advisory service).

## Static-analysis triage

The recorded six medium findings are B615 alerts on Transformers pretrained-loading calls. The runtime loads verified local checkpoint files with remote code disabled; safetensors are required for VLM and table models. TrOCR's legacy official binary uses a hard-coded upstream SHA-256 and weights-only loading. Local path loading does not need a mutable remote repository revision. The low findings concern explicit subprocess creation and deterministic experiment RNG. Subprocesses use argument arrays rather than shell execution; the seeded generators are used for repeatable experiments, not security tokens. The high-severity Bandit gate passed.

## Residual operating limitations

The RSS supervisor polls rather than imposing an operating-system hard memory ceiling. Native libraries can allocate memory between polls or contain unknown bugs. Untrusted document parsing should be isolated using a separately configured operating-system sandbox for adversarial use. Do not rely on content evidence as a semantic correctness guarantee. VLM proposals remain unverified until supported by the configured checks. CSV escaping is intended for initial spreadsheet import; saving and re-opening with a third-party spreadsheet may alter escaping, so use JSON as the exact source representation. Model manifests protect files against accidental modification relative to trusted recorded hashes; they are not signed supply-chain attestations. No web server is started during local inference. No remote CI run or public deployment has been performed.

References: [OWASP CSV injection](https://community.owasp.org/attacks/CSV_Injection), [GitHub Python CI](https://docs.github.com/en/actions/tutorials/build-and-test-code/python), [pip-audit](https://github.com/pypa/pip-audit).

## Re-run advisory and integrity checks

~~~powershell
.\.venv\Scripts\python.exe scripts/freeze_project.py
.\.venv\Scripts\python.exe -m pip_audit -r results/security/advisory-input-final.txt --no-deps --disable-pip --progress-spinner off -f json -o results/security/dependency-audit-final.json
.\.venv\Scripts\python.exe scripts/verify_integrity.py
~~~

The full audit correctly returns nonzero while the unresolved advisory remains. Only the hosted CI advisory gate has the explicitly documented exception.

## Advisory follow-up

The upstream GitHub advisory GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940), last updated December 22, 2026, still lists affected releases through Pillow 13.0.0 and no patched release. The existing scoped exception remains documented. VERIDOC does not invoke ImageMath division/modulo. [Upstream advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
