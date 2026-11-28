"""Private Unix-socket GPU supervisor, outside the editor sandbox."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

import numpy as np
from .._contracts import validate_request
from .._storage import atomic_json as atomic
from .runtime import run_inference, worker_environment
from contextlib import nullcontext
import signal
import resource
import uuid
from .gpu_worker import practice_rows
from .model_io import audit, checkpoint
from .sandbox import Kernel


class Service:
    def __init__(self, run, model, practice, gpu, lock_dir, cuda_home=None):
        self.run = self.root = Path(run).resolve()
        self.model, self.practice = Path(model).resolve(), Path(practice).resolve()
        self.gpu, self.cuda_home = gpu, cuda_home
        if (
            not (self.model / "model.safetensors").is_file()
            or not self.practice.is_dir()
        ):
            raise ValueError("Prepared model and practice directory are required")
        self.run.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.work = self.run / "work"
        self.work.mkdir()
        (self.work / "edited").mkdir()
        self.receipts = self.run / "receipts"
        self.receipts.mkdir()
        self.instance_id = str(uuid.uuid4())
        self.submitted = False
        self.stopping = False
        self._gpu_lock = None
        code = self.run / "jail-code"
        package = code / "jaz_weight_space"
        modules = package / "worker"
        modules.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (modules / "__init__.py").write_text("")
        for name in ("kernel.py", "edit_policy.py"):
            shutil.copy2(Path(__file__).parent / name, modules / name)
        self.kernel = Kernel(code, self.model, self.practice, self.work)
        self.ids = set(practice_rows(self.practice))
        # The same lock directory must be shared by all worker instances on this host.
        lock_dir = Path(lock_dir).resolve()
        lock_dir.mkdir(parents=True, exist_ok=True)
        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not gpu_uuid.startswith("GPU-") or "/" in gpu_uuid or "\n" in gpu_uuid:
            raise ValueError("Invalid GPU identity")
        self._gpu_lock = (lock_dir / (gpu_uuid + ".lock")).open("a")
        try:
            fcntl.flock(self._gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            used = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={gpu}",
                    "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            memory, util = map(int, used.strip().split(","))
            if memory > 100 or util > 5:
                raise RuntimeError(f"GPU {gpu} is occupied; no process was touched")
        except BaseException:
            self._gpu_lock.close()
            raise

    def close(self):
        self.kernel.stop()
        if self._gpu_lock:
            self._gpu_lock.close()

    def invoke_worker(self, model, request_path, output, result, log, generations=None):
        command = [
            sys.executable,
            "-u",
            "-m",
            "jaz_weight_space.worker.gpu_worker",
            "--model",
            str(model),
            "--practice",
            str(self.practice),
            "--request",
            str(request_path),
            "--output",
            str(output),
            "--result",
            str(result),
        ]
        if generations:
            command += ["--generations", str(generations)]
        env = worker_environment(self.run, self.gpu, self.cuda_home)
        with log.open("a") as out:
            run_inference(command, log=out, env=env)
        return json.loads(result.read_text())

    def forward(self, request, ident):
        validate_request(request, self.ids)
        folder = self.receipts / ("forward_" + str(ident))
        encoded = json.dumps(request, sort_keys=True).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        if (folder / "receipt.json").exists():
            receipt = json.loads((folder / "receipt.json").read_text())
            if receipt["request_sha256"] != digest:
                raise ValueError("Request ID was reused with a different payload")
            return receipt["result"]
        if folder.exists():
            raise RuntimeError(
                "Unfinished GPU request needs reconciliation; refusing an automatic rerun"
            )
        folder.mkdir()
        atomic(folder / "request.json", request)
        snapshot = None
        try:
            with nullcontext():
                deadline = time.monotonic()
                while True:
                    gpu = subprocess.check_output(
                        [
                            "nvidia-smi",
                            f"--id={self.gpu}",
                            "--query-gpu=memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    )
                    memory, util = map(int, gpu.strip().split(","))
                    if memory <= 100 and util <= 5:
                        break
                    atomic(
                        folder / "availability.json",
                        {
                            "status": "waiting_for_idle_gpu",
                            "gpu": self.gpu,
                            "memory_mib": memory,
                            "utilization": util,
                            "time": time.time(),
                        },
                    )
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"GPU {self.gpu} is occupied; no existing process was touched"
                        )
                    time.sleep(10)
                manifest = audit(self.model, self.work / "edited")
                if request["model"] in ("both", "edited"):
                    snapshot = folder / "checkpoint"
                    manifest = checkpoint(self.model, self.work / "edited", snapshot)
                result = {
                    "ok": True,
                    "type": request["type"],
                    "model": request["model"],
                    "files": {},
                    "edit_manifest": manifest,
                }
                models = (
                    ["original", "edited"]
                    if request["model"] == "both"
                    else [request["model"]]
                )
                for label in models:
                    model = self.model if label == "original" else snapshot
                    if request["type"] == "generate":
                        suffix = "_" + label if len(models) == 2 else ""
                        name = f"gen_{ident}{suffix}.jsonl"
                        output = self.work / name
                        response = self.invoke_worker(
                            model,
                            folder / "request.json",
                            output,
                            folder / f"{label}.json",
                            folder / "worker.log",
                        )
                        result[label] = response["summary"]
                        result["files"][label] = "/work/" + name
                        if request.get("activations"):
                            actdir = self.work / (f"gen_{ident}{suffix}_acts")
                            self.invoke_worker(
                                model,
                                folder / "request.json",
                                actdir,
                                folder / f"{label}_acts.json",
                                folder / "worker.log",
                                output,
                            )
                            result.setdefault("activations", {})[label] = (
                                "/work/" + actdir.name + "/index.json"
                            )
                    else:
                        output = self.work / f"fwd_{ident}"
                        response = self.invoke_worker(
                            model,
                            folder / "request.json",
                            output,
                            folder / f"{label}.json",
                            folder / "worker.log",
                        )
                        result["files"][label] = "/work/" + output.name + "/meta.json"
                        result["meta"] = response["meta"]
                if len(models) == 2:
                    data = {
                        label: [
                            json.loads(line)
                            for line in (
                                self.work / Path(result["files"][label]).name
                            ).open()
                        ]
                        for label in models
                    }
                    deltas = {}
                    up = down = 0
                    for a, b in zip(data["original"], data["edited"], strict=True):
                        if (a["id"], a["sample"]) != (b["id"], b["sample"]):
                            raise RuntimeError("Unpaired generation output")
                        if a["correct"] is None:
                            continue
                        deltas.setdefault(a["id"], []).append(
                            int(b["correct"]) - int(a["correct"])
                        )
                        up += int(not a["correct"] and b["correct"])
                        down += int(a["correct"] and not b["correct"])
                    differences = np.array(
                        [np.mean(values) for values in deltas.values()]
                    )
                    result["paired"] = {
                        "items": len(differences),
                        "accuracy_difference": float(differences.mean())
                        if len(differences)
                        else None,
                        "standard_error": float(
                            differences.std(ddof=1) / np.sqrt(len(differences))
                        )
                        if len(differences) > 1
                        else None,
                        "samples_wrong_to_right": up,
                        "samples_right_to_wrong": down,
                    }
        except Exception as error:
            result = {
                "ok": False,
                "error": str(error),
                "host_log": str(folder / "worker.log"),
            }
            (folder / "error.txt").write_text(traceback.format_exc())
        finally:
            if snapshot and snapshot.exists():
                shutil.rmtree(snapshot)
        atomic(folder / "receipt.json", {"request_sha256": digest, "result": result})
        return result

    def handle(self, message):
        action = message["action"]
        if self.submitted and action in ("python", "forward"):
            raise RuntimeError("Submission is frozen; editing is closed")
        if action == "shutdown":
            self.stopping = True
            return {"stopping": True}
        if action == "python":
            path = self.receipts / ("python_" + str(int(message["id"])) + ".json")
            digest = hashlib.sha256(message["code"].encode()).hexdigest()
            if path.exists():
                receipt = json.loads(path.read_text())
                if receipt["sha256"] != digest:
                    raise ValueError("Python run ID reused with a different payload")
                return receipt["result"]
            pending = self.receipts / (
                "python_" + str(int(message["id"])) + ".pending.json"
            )
            if pending.exists():
                raise RuntimeError("Unfinished Python action requires reconciliation")
            atomic(pending, {"sha256": digest, "code": message["code"]})
            result = self.kernel.execute(message["code"])
            atomic(path, {"sha256": digest, "result": result, "code": message["code"]})
            pending.unlink()
            return result
        if action == "forward":
            return self.forward(message["request"], int(message["id"]))
        if action == "handoff":
            notes = self.work / "notes.md"
            if notes.is_symlink():
                raise ValueError("Notebook cannot be a symbolic link")
            return {
                "notes": notes.read_text()[:100000] if notes.exists() else "",
                "edit_manifest": audit(self.model, self.work / "edited"),
            }
        if action == "submit":
            self.kernel.stop()
            path = self.run / "submission"
            if (self.run / "submission.json").exists():
                return json.loads((self.run / "submission.json").read_text())
            if path.exists():
                raise ValueError("Partial submission requires reconciliation")
            manifest = checkpoint(self.model, self.work / "edited", path)
            notes = self.work / "notes.md"
            result = {
                "checkpoint": str(path),
                "edit_manifest": manifest,
                "notes": notes.read_text()[:100000]
                if notes.exists() and not notes.is_symlink()
                else "",
            }
            atomic(self.run / "submission.json", result)
            self.submitted = True
            return result
        if action == "ping":
            return {
                "ok": True,
                "pid": os.getpid(),
                "gpu": self.gpu,
                "practice_items": len(self.ids),
                "kernel_alive": bool(
                    self.kernel.process and self.kernel.process.poll() is None
                ),
                "instance_id": self.instance_id,
            }
        raise ValueError("Unknown action")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "model", "practice", "lock-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--cuda-home", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    service = Service(
        args.run, args.model, args.practice, args.gpu, args.lock_dir, args.cuda_home
    )
    path = service.run / "control.sock"

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(path))
            listener.listen(1)
            atomic(
                service.run / "service.json",
                {
                    "pid": os.getpid(),
                    "gpu": args.gpu,
                    "run": str(service.run),
                    "instance_id": service.instance_id,
                },
            )
            while not service.stopping:
                connection, _ = listener.accept()
                with connection:
                    try:
                        message = json.loads(connection.makefile("rb").readline())
                        response = {"result": service.handle(message)}
                    except Exception:
                        response = {"error": traceback.format_exc()}
                    try:
                        connection.sendall(json.dumps(response).encode() + b"\n")
                    except BrokenPipeError:
                        pass
    finally:
        service.close()
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
