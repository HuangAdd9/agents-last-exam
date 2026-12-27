"""Stdlib-only command broker, executed by the task image's existing Python."""
from __future__ import annotations

import json
import os
import platform
import runpy
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def publish(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def stop(root: Path) -> dict:
    # 先阻止迟到的启动/命令，再按 PID 和启动时间定位本次 broker。
    (root / "stop.request").touch()
    state = root / "state.json"
    if not state.exists():
        return {"stopped": True, "not_started": True}
    identity = json.loads(state.read_text())
    pid = identity["pid"]
    report = root / "stopped.json"
    if not report.exists():
        try:
            started = Path(f"/proc/{pid}/stat").read_text().split()[21]
            if started == identity["started"]:
                os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except FileNotFoundError:
            pass
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if report.exists():
            data = json.loads(report.read_text())
            if data.get("identity") == identity and data.get("stopped") is True:
                return data
            raise RuntimeError("Guest process cleanup was not confirmed")
        time.sleep(0.05)
    raise RuntimeError("Guest broker exited without confirming descendant cleanup")


def serve(root: Path) -> None:
    # 复用 ALE 已测试的 subreaper；连 setsid 后台进程也属于本次回收范围。
    tree_class = runpy.run_path(str(root / "supervision.py"))["_LinuxProcessTree"]
    tree = tree_class()
    identity = {"pid": os.getpid(), "started": Path("/proc/self/stat").read_text().split()[21]}
    publish(root / "state.json", identity)

    def interrupted(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        ready = {
            "type": "ready", "identity": identity,
            "platform": platform.uname()._asdict(),
            "environment": {key: os.environ.get(key) for key in
                            ("PATH", "VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")},
        }
        print(json.dumps(ready), flush=True)
        for line in sys.stdin:
            if (root / "stop.request").exists():
                break
            request = json.loads(line)
            if request.get("type") != "execute":
                raise ValueError("Only execute requests are supported")
            command = request["command"]
            if not isinstance(command, str):
                raise TypeError("command must be a string")
            with tempfile.TemporaryFile() as output:
                # 不激活 harness 的 venv，也不传宿主 env；保留镜像原始环境。
                process = subprocess.Popen(
                    ["/bin/bash", "-c", command], cwd=request["cwd"],
                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                error = ""
                try:
                    process.wait(timeout=float(request["timeout"]))
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    error = "Command timed out; its process group was terminated"
                tree.reap_exited_children(exclude_pid=process.pid)
                output.seek(0)
                raw = output.read(1_000_001)
                if len(raw) > 1_000_000:
                    output.seek(-500_000, os.SEEK_END)
                    raw = raw[:500_000] + b"\n[output middle truncated]\n" + output.read()
                text = raw.decode("utf-8", errors="replace")
                result = {"output": text, "returncode": 124 if error else process.returncode,
                          "exception_info": error}
            print(json.dumps(result), flush=True)
    finally:
        tree.stop()
        publish(root / "stopped.json", {"stopped": True, "identity": identity})


if __name__ == "__main__":
    directory = Path(sys.argv[2])
    if sys.argv[1] == "--stop":
        print(json.dumps(stop(directory)))
    elif sys.argv[1] == "--serve":
        serve(directory)
    else:
        raise SystemExit("Expected --serve or --stop")
