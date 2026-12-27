"""Docker transport for the existing ALE sandbox, without host env forwarding."""
from __future__ import annotations

import asyncio
import inspect
import json
import uuid
from pathlib import Path

from ale_run.agents._cli_runtime import write_private_json
from ale_run.executors._sandbox_entry import _LinuxProcessTree


async def docker(*args: str, payload: bytes | None = None, timeout: float = 35):
    process = await asyncio.create_subprocess_exec(
        "docker", *args, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(payload), timeout)
    except BaseException:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    if process.returncode:
        raise RuntimeError("Docker 操作失败: " + stderr.decode(errors="replace"))
    return stdout


async def start(executor):
    sandbox = executor.sandbox
    if not sandbox.is_linux or sandbox.metadata.get("provider") != "docker":
        raise ValueError("mini_swe_agent 当前仅支持 Linux Docker 任务环境")
    target = sandbox.metadata.get("container_id") or sandbox.metadata.get("container_name")
    if not target:
        raise ValueError("ALE sandbox 缺少 container_id")
    info = json.loads(await docker("inspect", str(target)))[0]
    if not info["State"]["Running"]:
        raise RuntimeError("ALE 任务容器尚未运行")
    descriptor = {"container": info["Id"], "python": sandbox.python,
                  "root": "/tmp/ale-mini-swe-" + uuid.uuid4().hex, "staged": False}
    control = Path(executor.work_dir) / "guest.json"
    write_private_json(control, descriptor)
    supervision = (
        "import ctypes,os,signal,time\nfrom pathlib import Path\n"
        "_PROCESS_STOP_TIMEOUT_S=20.0\n" + inspect.getsource(_LinuxProcessTree)
    )
    files = {"guest.py": Path(__file__).with_name("guest.py").read_text(),
             "supervision.py": supervision}
    upload = (
        "import json,sys; from pathlib import Path; "
        "root=Path(sys.argv[1]); root.mkdir(mode=0o700); "
        "files=json.load(sys.stdin); "
        "[(root/name).write_text(text) for name,text in files.items()]"
    )
    await docker("exec", "-i", descriptor["container"], sandbox.python, "-I", "-c", upload,
                 descriptor["root"], payload=json.dumps(files).encode())
    descriptor["staged"] = True
    write_private_json(control, descriptor)
    process = await asyncio.create_subprocess_exec(
        "docker", "exec", "-i", descriptor["container"], sandbox.python, "-I",
        descriptor["root"] + "/guest.py", "--serve", descriptor["root"],
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, limit=16 * 1024 * 1024,
    )
    try:
        line = await asyncio.wait_for(process.stdout.readline(), 30)
        ready = json.loads(line)
        if ready.get("type") != "ready":
            raise RuntimeError("Guest command broker did not become ready")
        return process, ready
    except BaseException:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise


async def stop(executor) -> None:
    control = Path(executor.work_dir) / "guest.json"
    if not control.exists():
        return
    descriptor = json.loads(control.read_text())
    if not descriptor["staged"]:
        return
    # 容器已停止/删除也意味着本次任务进程已退出；Docker 本身不可达则报错。
    try:
        info = json.loads(await docker("inspect", descriptor["container"]))[0]
    except RuntimeError as exc:
        if "No such object" not in str(exc) and "No such container" not in str(exc):
            raise
        info = {"State": {"Running": False}}
    if info["State"]["Running"]:
        raw = await docker(
            "exec", descriptor["container"], descriptor["python"], "-I",
            descriptor["root"] + "/guest.py", "--stop", descriptor["root"], timeout=35,
        )
        report = json.loads(raw)
        if report.get("stopped") is not True:
            raise RuntimeError("MiniSWE 容器内派生进程尚未确认退出")
    else:
        report = {"stopped": True, "container_stopped": True}
    write_private_json(Path(executor.work_dir) / "guest_cleanup.json", report)
