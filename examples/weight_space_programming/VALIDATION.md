# Packaged integration validation

The `jaz-weight-space` package was tested on sketch5 alongside the existing
50-pass experiment. Tests used a separate run directory, GPU 1, and private
compiler caches. The original controller and worker continued on GPU 2; its
$100 API allowance was unchanged. The integration worker was shut down after
validation and GPU 1 was released.

## Results

- The local suite passed 99 tests, with three Linux/worker-dependent tests
  skipped. The subsequent sandbox mount regression passed locally as well.
- The PR was then isolated onto clean JAZ `main`, excluding the unrelated
  filesystem feature: all 44 locally supported integration tests passed, with
  three worker tests skipped. Ruff lint and formatting checks passed.
- Installed-package tests on sketch5 passed 41 controller/API tests and all
  six worker tests. Package entrypoints and the offline JAZ demonstration passed.
- Two real Qwen3.5-0.8B GPU smoke runs each completed ten passes and froze a
  submitted checkpoint. They exercised teacher-forced log probabilities and
  activations, paired original/edited generation, and generated-token activation
  capture through the JAZ controller and Unix-socket worker.
- A simulated API credit failure stopped execution. Explicit recovery retained
  the spending reservation and conversation, and preserved the same persistent
  Python kernel. No action was replayed to reconstruct state.
- The final submitted checkpoint had exactly one changed BF16 tensor entry,
  matching the scripted edit. Teacher-forced log probabilities were finite.
  The source checkpoint's SHA-256 remained unchanged.
- The final sandbox was separately exercised on sketch5: weights remained
  available, Python state persisted between calls, and host home, credentials,
  network, GPU access, and gradients were unavailable to editor code.

The smoke tests used the real OpenAI SDK with `httpx.MockTransport`. They made
**zero real API requests and spent $0**. Provider availability, actual billing,
and live API behavior were not tested. Generation was capped at 16 target tokens;
these tests establish integration behavior, not benchmark quality.

## Artifact identity and scope

Final wheel: `jaz_weight_space-0.1.0-py3-none-any.whl`

```text
SHA-256: 54ef1e64f48a56b1df1836131cf2d54beb47e26e7c33b25751735b086e397ec4
```

The second complete GPU run used wheel
`6f3823f6019c305640d5f6601f8229a1f29312b908c15190378b6e6843127de5`.
Only `worker/sandbox.py` changed afterward: the interpreter mount was narrowed
from the parent of `sys.base_prefix` to the runtime directory itself, preventing
a system Python prefix from exposing the host root. The final wheel's sandbox
passed the real-host persistent-kernel check and all six worker tests; the full
GPU smoke was not repeated for that isolated change.

Tests reused the host's existing pinned dependency environments without modifying
them. A fresh dependency installation on another host remains unverified.
Model weights, raw API histories, credentials, and private run records are not
included in this repository. The active experiment was not migrated; migration
and held-out MATH-500/GSM8K evaluation remain separate operations.
