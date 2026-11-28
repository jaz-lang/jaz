# Weight-space programming with JAZ

This example integrates the **controller** for a weight-editing experiment through
JAZ's existing public interfaces. An editor LLM writes Python that inspects and
modifies a separate target model, requests forward passes, and submits a final
checkpoint. The target in this experiment is Qwen3.5-0.8B; the editor's own weights
are outside the experiment.

The optional `jaz-weight-space` distribution packages the controller, the isolated
Linux GPU worker, the direct Responses editor, and receipt-based recovery. It
adds no dependencies to JAZ core. Controller and worker extras install into
separate environments; only the controller requires JAZ and provider credentials.
The controller supports Linux and macOS; the worker requires Linux, bubblewrap,
an NVIDIA GPU, and a compatible CUDA toolkit. This remains a research integration
outside the stable `jaz` API.

## Try the integration offline

From the repository root, with JAZ installed in your environment:

```bash
python -m examples.weight_space_programming
python -m pytest -q tests/test_weight_space_programming.py
```

The first command exercises the actual JAZ loop with `MockLLM` and a scripted
worker. Its JSON output explicitly says `mock-plumbing-only` and
`model_inference: false`. It executes no editor Python, makes no API requests,
loads no model, and reports no accuracy. Temporary trace files are cleaned up.
The socket tests open a local Unix socket; an environment that blocks sockets
needs to allow that test operation.

## Fit with the repository

The repository separates the agent loop into `BaseLLM`, `BaseProtocol`, and
`BaseREPL`, with execution limits and tracing supplied by hooks. The experiment
fits those interfaces directly:

| Responsibility | Integration |
| --- | --- |
| Editor completion and usage | Caller-supplied `jaz.llm.BaseLLM` |
| Paper's fenced `python` / `forward` format | `PaperProtocol` |
| Dispatch to the isolated worker | `PaperREPL` and `Backend` |
| Successful GPU-pass budget and action receipts | `Run` |
| Editor call/reported-cost budget across handoffs | One outer `BudgetPool` |
| Forty-response conversation segments | `IterationLimit` plus explicit handoff |
| Disable recursive agents | `RecursionLimit(max_depth=1)` |
| Standard JAZ traces | One `TrajectoryRecorder` per conversation segment |

```mermaid
flowchart LR
    L[Editor BaseLLM] <--> J[JAZ loop: protocol + REPL + hooks]
    J <--> C[Run ledger + socket client]
    C <--> S[Trusted GPU supervisor]
    S <--> K[Isolated persistent CPU kernel]
    S --> G[Original and edited target inference]
    S --> F[Frozen submitted checkpoint]
    F --> E[Separate held-out evaluation]
```

The custom REPL dispatches source strings; it never uses host `exec` or exposes a
host Python namespace. OS isolation belongs to the worker. The socket itself does
not provide isolation. PyTorch, Transformers, vLLM, the Qwen tensor rules, graders,
and benchmark datasets belong with the optional worker environment.

`ConfigOverride` scopes the three components to this run. Only public JAZ imports
are used. The example neither changes default configuration nor adds hooks to
unrelated invokes. An ambient `jaz.scope` with extra inputs is rejected before the
first editor request so the experiment's initial prompt remains explicit. Other
ambient hooks should be recorded by the operator because they can affect behavior.

## Connect a real worker

Run the controller on the same persistent host as its worker. Start a **fresh,
dedicated** compatible supervisor first; use its private `control.sock`. A second
controller must never attach to an active experiment. The following host-side
function demonstrates the wiring without choosing a provider or starting a job:

```python
from pathlib import Path
from jaz.llm import BaseLLM
from jaz_weight_space import Run, SocketBackend, run_editor


def edit_target(
    llm: BaseLLM,
    worker_run: Path,
    prompt: str,
    practice_ids: set[str],
):
    worker = SocketBackend(worker_run / "control.sock")
    # This directory must be new and outside the editor's writable workspace.
    with Run(worker_run / "controller", worker, practice_ids, budget=50) as run:
        return run_editor(llm, run, prompt, calls_budget=600)
```

Pass the pinned experiment prompt and IDs from its practice split. Provision model
weights and held-out data through the worker's operator tooling. Credentials stay
with the host-side LLM backend; they are absent from the RPC messages and sandbox.

For the current replication, retain the tested direct API backend's **4096 editor
output-token limit**, pre-request cost reservations, durable spending ledger,
reasoning continuity, and zero automatic retries. The target model's separate
generation cap stays **32768 tokens**. Using another `BaseLLM` is an available
extension point but changes the experiment and requires its own validation.

### Worker contract

`SocketBackend` uses the existing supervisor's newline-delimited JSON wire format:

| Operation | Request | Expected result |
| --- | --- | --- |
| Python | `action=python`, `code`, `id` | String `output`; optional `kernel_reset` |
| Forward | `action=forward`, `request`, `id` | Boolean `ok`, metrics and artifact paths |
| Handoff | `action=handoff` | Notebook and edit manifest; kernel stays alive |
| Submit | `action=submit` | Nonempty `checkpoint` identifying a frozen checkpoint |

Responses wrap results in `{"result": ...}`; `{"error": ...}` is a terminal
supervisor failure. An ordinary failed forward evaluation returns `ok: false`
and consumes a request ID but no successful pass. Python execution errors can
be returned as kernel output for the editor to inspect. Disconnects and malformed
receipts stop the controller.

The trusted supervisor must enforce isolation, request limits after tokenization,
tensor shape/dtype/edit restrictions, immutable original weights, receipt/payload
identity, GPU ownership, and submission freezing. The controller checks the
receipt's shape; it cannot prove a remote checkpoint is frozen. A read-only
handoff snapshot is insufficient for submission. A local fake worker tests only
this interface, not these GPU or isolation guarantees.

## Budgets, handoffs, and recovery

The example preserves the 10/25/50 successful-pass choices, 300 Python actions,
40-response handoffs, explanation notice before turn 29 in the 50-pass setting,
and generation/teacher-forced request limits. Request validation uses only supplied
practice IDs. Tokenized lengths and tensor edits must also be validated by the
worker. Observations are losslessly quoted JSON, matching the prototype adaptation.

There are three separate resource controls:

1. `Run` durably counts successful target-model passes and Python actions.
2. `BudgetPool` counts editor requests and reported cost across every handoff in
   one `run_editor` invocation.
3. The LLM backend enforces the lifetime provider spending cap, including any
   reserved cost for requests whose billing outcome is unknown.

`BudgetPool(cost_budget=...)` checks accumulated reported cost before the next
request. It cannot reserve an unknown next request's maximum cost and can exceed
that reported-cost threshold by one completion. It is insufficient on its own for
the replication's hard $100 allowance. On a controller restart, restore the
provider ledger and pass the remaining call/cost allowance; do not reset either.

Every mutating worker action is recorded as pending before dispatch. The pending
marker remains after an ambiguous failure, so another action cannot silently run.
The state and event journal are flushed to disk. `Run` also holds a process lock
for its lifetime and refuses to overwrite an existing run directory. Filesystem
durability and an independent backup remain operator responsibilities.

`Run(..., resume=True)` reopens an explicitly reconciled ledger with the same
practice IDs and pass budget. It rejects pending or submitted runs. The current
schema is intentionally separate from the operational prototype's ledger; there
is no automatic migration of an active experiment.

Before resuming, reconcile pending actions against authoritative worker receipts,
restore the correct kernel/checkpoint, and restore the provider's conversation
and cost history. Supply `resume_messages`, the original segment's completed-turn
count as `resume_segment_turns`, and a new `trajectory_suffix` to `run_editor`.
The turn count must agree with the ledger. Traces are audit artifacts: replaying
their Python into a live kernel can apply edits twice. There is no automatic
kernel reconstruction or restart in this example.

## Integration review and next steps

The review covered the public exports/configuration, agent loop, protocol and REPL
contracts, LLM/retry/usage interfaces, budget/iteration/recursion/trajectory hooks,
filesystem API, packaging, and the prototype controller/worker/recovery code.
The existing APIs support the experiment without a change to `src/jaz`.

The extraction tightens four prototype behaviors:

- Worker exceptions propagate instead of becoming recoverable formatting errors.
- Submission requires the worker's frozen-checkpoint receipt.
- Python and submission actions also retain pending state after uncertain outcomes.
- Fresh-run ownership and explicit resume prevent accidental ledger reuse; resumed
  segment boundaries are checked against persisted turn counts.

The tests cover these cases through the real JAZ loop, malformed actions, practice
ID restrictions, request caps, handoffs, shared budgets, namespace/configuration
boundaries, observation quoting, and the actual Unix-socket transport.

The package now contains the worker, provider ledger, controller launcher, and
recovery helpers. Model weights, practice data, exact prompts, and held-out data
are explicit operator-supplied assets. The live experiment remains on its pinned
prototype source; this package is tested through a separate worker and run.

Held-out evaluation of the original experiment remains a separate step. Its final
checkpoint must be evaluated on MATH-500 and GSM8K before claiming a benchmark
improvement. A second model/task would help determine which interfaces deserve
promotion into the stable `jaz` API.

The current practice improvements motivate this integration. They are not a
completed benchmark result or evidence that the method generalizes. No model
weights, user run logs, credentials, or machine-specific launch commands are
included here.

## Experiment provenance

The target is [Weight-Space Programming, Experiment 8](https://rikiyat.github.io/blog/weight-space-programming/).
Released assets are pinned to
[`RikiyaT/lm_understand-logs` revision `4d09ba6d6a7e891dd8063974dfe81b3d78e3494f`](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f).
The target model revision is
`Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`.

The complete original kernel/forward server was not released. The prototype
reconstructs it and documents deviations in seeds, handoff packaging, observation
quoting, editor output limit, GPU/runtime, and activation replay. This example
preserves the controller policy; it makes no claim of bit-identical reproduction.
Released prompts, datasets, and reference edits are not vendored. The packaged
math answer extractor is adapted from the pinned MIT-licensed upstream script;
its copyright and license are included in `THIRD_PARTY_LICENSES.txt`.

## Install and launch the packaged integration

Build the wheel from the repository root:

```bash
uv build --wheel examples/weight_space_programming
```

For a fresh Linux installation, install the wheel with `[controller,test]` in a
Python 3.12 controller environment and with `[worker]` in a separate Python 3.12
inference environment. The controller extra pins JAZ 0.2.0b1 and OpenAI SDK 2.54.0;
the worker extra pins the tested PyTorch, Transformers, vLLM, FLA, NumPy, and
safetensors versions. To use this checkout's JAZ, install the root project into
the controller environment first. The base wheel imports without either extra.

Provide a CUDA 13-compatible driver/toolkit and `bwrap` on the worker host. Pass
its actual toolkit directory via `--cuda-home`; the tested host uses the packaged
CUDA 13 compiler layout. Python wheel installation does not install the host
GPU driver or configure bubblewrap permissions. Source and compiler caches are
scoped to the new run. Use durable storage with enough room for checkpoints and
activation arrays, and back up the entire run outside the editor's mounts.

With the worker environment active, start a dedicated worker in its own service
or terminal session (all paths below are examples):

```bash
jaz-weight-worker \
  --run /srv/jaz-weight-space/runs/run-001 \
  --model /srv/jaz-weight-space/models/qwen-text \
  --practice /srv/jaz-weight-space/data/practice \
  --gpu 1 \
  --lock-dir /srv/jaz-weight-space/gpu-locks \
  --cuda-home /usr/local/cuda-13.0
```

The run directory must be new. All instances on a host should share `--lock-dir`.
The worker takes a GPU UUID lock and refuses an occupied GPU. It rechecks GPU
availability before inference, creates only its own subprocess groups, and stops
only those groups on timeout or shutdown. Original model and practice directories
are mounted read-only in the kernel; host home, credentials, network, and GPU
access are absent there. The supervisor revalidates edits before each inference
request and freezes submission outside `/work`.

With the controller environment active, provide the credential through stdin to
launch a detached controller:

```bash
jaz-weight-controller \
  --worker-run /srv/jaz-weight-space/runs/run-001 \
  --practice /srv/jaz-weight-space/data/practice \
  --prompt /srv/jaz-weight-space/prompts/p50.txt \
  --passes 50 --max-api-cost-usd 100 --max-output-tokens 4096 \
  --api-key-stdin --detach
```

Stdin reads one line; supply it from a private credential tool or pipe. The key is
passed to the detached child through a pipe and kept in controller memory. It is
absent from command arguments, child environments, the worker, and logs. Core
dumps are disabled. Closing the initiating connection does not stop the detached
controller. The worker's process lifetime is owned separately by its operator.

The worker writes `service.json`, `receipts/`, `work/`, and eventually
`submission/`. The controller writes `controller-status.json`,
`controller/state.json`, `controller/events.jsonl`, ATIF trajectories, and
`controller/api/`. API records retain exact requests/responses for continuation,
including opaque encrypted reasoning. Keep the run directory private.

### Provider accounting and recovery

`ResponsesEditor` reserves counted input plus the complete output allowance before
each generation request. Accounting uses integer microdollars. The pinned standard
API profile conservatively allows $50/M input and $75/M output, covering the
long-context and cache-write cases; these are upper bounds, not billed rates.
The pricing basis was checked against the [official model documentation](https://developers.openai.com/api/docs/models/gpt-6-astra)
and [pricing tables](https://developers.openai.com/api/docs/pricing) on 2026-11-27.
Other endpoints, service tiers, and models need a separately reviewed profile.

Known valid usage replaces that request's reservation. Missing/invalid usage and
transport failures retain their reservation. Incomplete replies, refusals,
unexpected tool calls, and inconsistent usage stop before an action can execute.
Both SDK and JAZ retries are disabled. A handoff resets conversation context while
retaining the ledger. An API budget cannot be increased or silently reset on resume.

For an API failure with a live worker, inspect `controller/api/call_*/error.json`
and `response.json`, then record SHA-256 hashes of `controller/state.json` and
`controller/api/checkpoint.json`. Resume the same controller command with
`--resume-state-sha256 HASH` and `--resume-api-sha256 HASH`, preserving the cap,
paths, prompt, and remaining call allowance. The worker instance and kernel must
still match. A credit/rate/transport failure can be explicitly retried with its
old reservation retained. A response cut at its output limit can resume only with
an explicitly increased limit. Refusals and policy errors require resolution;
the recovery path does not retry them.

If a worker action is pending, use `recovery.reconcile_action` with separately
reviewed hashes of the controller state and matching worker receipt. It validates
the payload and counts the receipt exactly once without dispatching GPU/Python
work. Missing receipts, a lost kernel, or a completed API response whose action is
uncertain require manual reconciliation. The launcher refuses to guess or replay
those states. A reboot preserves disk records but does not restore Python memory.

### Isolated GPU smoke test

Start a fresh worker on an idle GPU as above, then use the controller environment:

```bash
jaz-weight-smoke --worker-run /srv/jaz-weight-space/runs/smoke-001
```

This uses the real SDK with `httpx.MockTransport` and **no real API calls**. It
runs real target-model inference through the packaged worker, checks the isolated
kernel, edits a single tensor entry, injects a simulated credit failure, resumes
without resetting the ledger or kernel, and freezes a checkpoint after ten tiny
forward requests. It covers teacher-forced log probabilities/activations, paired
original/edited generation, and generated-token activation capture. Its 16-token
generation cap is deliberately short and yields no scientific accuracy claim.

The test writes `smoke-result.json`. Once done, stop only that worker using the
operator-side `SocketBackend(run / 'control.sock').shutdown()` method. The normal
paper protocol does not expose this operation to the editor.
