"""Install and check a dedicated host-only MiniSWE interpreter."""
from __future__ import annotations

import asyncio
import fcntl
import json
import shutil
import sys
from pathlib import Path

from ale_run.agents._cli_runtime import run_command

from .config import MiniSweAgentConfig


async def ensure_python(config: MiniSweAgentConfig) -> Path:
    root = Path.home() / ".cache/ale/mini-swe-agent" / config.cli_version
    python = Path(config.host_python).expanduser().absolute() if config.host_python else root / "bin/python"
    root.parent.mkdir(parents=True, exist_ok=True)
    with root.with_name(root.name + ".lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)
        if not config.host_python:
            uv = shutil.which("uv")
            if not uv:
                raise RuntimeError("MiniSWE 自动准备宿主环境需要 uv，或设置 host_python")
            if not python.exists():
                result = await run_command([uv, "venv", "--python", sys.executable, str(root)])
                if result.returncode:
                    raise RuntimeError("无法创建 MiniSWE 宿主虚拟环境: " + result.stderr)
        probe = (
            "import json,sys,importlib.metadata as m; "
            "print(json.dumps({'mini':m.version('mini-swe-agent'),"
            "'litellm':m.version('litellm'),'prefix':sys.prefix}))"
        )
        result = await run_command([str(python), "-I", "-c", probe], timeout=30)
        if result.returncode and not config.host_python:
            result = await run_command([
                uv, "pip", "install", "--python", str(python),
                f"mini-swe-agent=={config.cli_version}", "litellm==1.105.2",
            ], timeout=600)
            if result.returncode:
                raise RuntimeError("MiniSWE 宿主依赖安装失败: " + result.stderr)
            result = await run_command([str(python), "-I", "-c", probe], timeout=30)
        if result.returncode:
            raise RuntimeError("host_python 中未安装 MiniSWE: " + result.stderr)
        versions = json.loads(result.stdout)
        if versions["mini"] != config.cli_version or versions["litellm"] != "1.105.2":
            raise RuntimeError("MiniSWE / LiteLLM 版本不匹配，需要 2.4.6 / 1.105.2")
        if Path(versions["prefix"]).resolve() == Path(sys.prefix).resolve():
            raise RuntimeError("MiniSWE 必须使用独立于 ALE 的宿主 Python 环境")
    return python
