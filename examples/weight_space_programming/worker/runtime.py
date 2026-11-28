"""Allowlisted child environment; API credentials never enter GPU subprocesses."""

from pathlib import Path
import os
import signal
import subprocess
import sys


def worker_environment(run: Path, gpu: int, cuda_home: Path | None = None) -> dict:
    package_parent = Path(__file__).resolve().parents[2]
    env = {
        "PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin",
        "HOME": str(run),
        "LANG": "C.UTF-8",
        "PYTHONPATH": str(package_parent),
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(run / "hf-cache"),
        "VLLM_CACHE_ROOT": str(run / "vllm-cache"),
        "TRITON_CACHE_DIR": str(run / "triton-cache"),
        "FLASHINFER_WORKSPACE_BASE": str(run / "flashinfer-cache"),
        "TORCHINDUCTOR_CACHE_DIR": str(run / "torch-cache"),
        "TMPDIR": str(run / "tmp"),
        "OMP_NUM_THREADS": "4",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    (run / "tmp").mkdir(exist_ok=True)
    if cuda_home:
        env["CUDA_HOME"] = str(cuda_home)
        env["PATH"] = str(cuda_home / "bin") + ":" + env["PATH"]
    return env


def run_inference(command: list[str], *, env: dict, log, timeout: float = 14400):
    """Reap only this operation's process group on timeout or supervisor shutdown."""
    process = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
    )
    try:
        result = process.wait(timeout=timeout)
        if result:
            raise subprocess.CalledProcessError(result, command)
    finally:
        # A failed parent can leave a vLLM child alive. The new session isolates
        # this group from every other GPU process and from the supervisor.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
