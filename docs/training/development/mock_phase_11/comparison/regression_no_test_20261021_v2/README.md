# Phase 11 — strict canonical TEST exclusion

This is a software-regression policy, not a new architecture/training phase.
The original tests, model code, frozen experiments and production runtime are
unchanged. `phase11_no_test_plugin.py` adds explicit SKIP markers before fixture
setup; it never deselects tests or converts unexpected read attempts into SKIPs.

The immutable split/manifest metadata identify 40 forbidden canonical samples.
The policy also blocks known duplicate image paths and NTFS file identities.
`sitecustomize.py` propagates a process-local audit guard to Python children via
temporary environment variables. NumPy/OpenCV readers are wrapped as additional
diagnostic protection. This is not an OS/native-code security sandbox.

The original attempt under `../regression_no_test_20261021_v1/` is retained:
2611 PASS, 73 SKIP, 1 FAIL. The failed legacy governance CLI attempted to hash a
TEST image; the guard denied the open before payload I/O. Its subprocess lost
the TEMP-root monkeypatch used by its parent fixture. This retry adds a specific
precollection SKIP for that dependency and normalizes redundant Windows path
separators in the diagnostic guard. No underlying test was rewritten.

Do not rerun the legacy unrestricted `--regression` wrapper. Outputs are
exclusive-create: another authorized run must use a new evidence directory,
preserve all previous attempts, and verify its own policy/collection first.
Self-tests exercise only temporary synthetic files.

`verify_closure.py` must be run after regression with
`PHASE11_NO_TEST_POLICY=<this directory>/policy.json` and a temporary
`PYTHONPATH=<this directory>;<workspace>`. It runs the existing synthetic runtime
smoke/frontend build, permitted integrity checks and all three pip checks.
It deliberately does not rehash TEST or other out-of-scope data payloads.

The final `closure.md`, `closure.json`, `results.json` and JUnit file distinguish
passed, skipped, failed and missing coverage. No test-case fraction is presented
as line/branch coverage or model-quality evidence.

Future coverage work, only if separately authorized, can isolate the legacy
governance CLI test inside a child with a TEMP-only fixture root, and give old
TRAIN/VAL loader tests an adapter that does not re-audit TEST. Do not weaken
production freshness checks or silently bypass them to make tests pass.

Canonical TEST was consumed in Phase7. Stopping further access does not restore
an untouched holdout. A future unbiased evaluation needs new untouched data with
verified labels/provenance. No Phase12, production activation or FP16 is approved.
