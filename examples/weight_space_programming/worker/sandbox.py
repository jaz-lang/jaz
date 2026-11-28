"""OS isolation and persistent-kernel lifetime; never run editor code on the host."""

import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys


class Kernel:
    def __init__(self, code: Path, model: Path, practice: Path, work: Path):
        self.code, self.model, self.practice, self.work = map(
            Path, (code, model, practice, work)
        )
        self.work.mkdir(parents=True, exist_ok=True)
        self.process = None
        self.log = None

    def command(self):
        # Fresh root exposes no host home, credentials, published edits, or held-out data.
        if Path(sys.prefix).resolve() == Path("/") or Path(
            sys.base_prefix
        ).resolve() == Path("/"):
            raise ValueError("A Python runtime rooted at / cannot be mounted safely")
        command = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            sys.prefix,
            sys.prefix,
            "--ro-bind",
            sys.base_prefix,
            sys.base_prefix,
            "--ro-bind",
            str(self.code),
            "/runner",
            "--ro-bind",
            str(self.model),
            "/model",
            "--ro-bind",
            str(self.practice),
            "/practice",
            "--bind",
            str(self.work),
            "/work",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "PATH",
            str(Path(sys.executable).parent) + ":/usr/bin",
            "--setenv",
            "HOME",
            "/work",
            "--setenv",
            "PYTHONPATH",
            "/runner",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "CUDA_VISIBLE_DEVICES",
            "",
            "--setenv",
            "HF_HUB_OFFLINE",
            "1",
            "--setenv",
            "TOKENIZERS_PARALLELISM",
            "false",
            "--setenv",
            "OMP_NUM_THREADS",
            "4",
            sys.executable,
            "-u",
            "-m",
            "jaz_weight_space.worker.kernel",
        ]
        return command

    def start(self):
        command = self.command()
        self.log = (self.work.parent / "kernel.stderr.log").open("a")
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            start_new_session=True,
        )

    def stop(self):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        if self.log:
            self.log.close()
        self.process = None

    def execute(self, code):
        if self.process is None or self.process.poll() is not None:
            self.stop()
            self.start()
        self.process.stdin.write(json.dumps({"code": code}) + "\n")
        self.process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(900):
                self.stop()
                return {
                    "output": "Execution exceeded 900 seconds.",
                    "kernel_reset": True,
                }
            line = self.process.stdout.readline()
        if not line:
            self.stop()
            return {
                "output": "Kernel exited; inspect the host kernel log for the cause.",
                "kernel_reset": True,
            }
        try:
            return json.loads(line)
        except ValueError:
            self.stop()
            return {
                "output": "Invalid kernel reply; the kernel was reset.",
                "kernel_reset": True,
            }
