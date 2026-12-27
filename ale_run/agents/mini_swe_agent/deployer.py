"""Run MiniSWE on the host; execute its actions only in ALE's Docker sandbox."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import time
from pathlib import Path
from typing import ClassVar

from ale_run.agents._cli_runtime import redact, secret_values, write_private_json
from ale_run.base_interface import AgentRunResult, BaseAgentDeployer, TrajectoryBuilder

from . import bridge
from .config import MiniSweAgentConfig
from .runtime import ensure_python
from .trajectory import parse_messages


class MiniSweAgentDeployer(BaseAgentDeployer):
    default_executor: ClassVar[str] = "local"
    supported_executors: ClassVar[frozenset[str]] = frozenset({"local"})
    hot_artifacts: ClassVar[tuple[str, ...]] = ("messages.jsonl", "stderr.log")

    @property
    def version(self) -> str:
        return self.config.cli_version

    async def install(self) -> None:
        if not self.executor.sandbox.is_linux or self.executor.sandbox.metadata.get("provider") != "docker":
            raise ValueError("MiniSWE 适配器需要 Linux Docker sandbox 和 local executor")
        Path(self.executor.work_dir).mkdir(parents=True, exist_ok=True)
        self._python = await ensure_python(self.config)
        self.actual_cli_version = self.config.cli_version
        self.cli_source = "official"

    @classmethod
    async def stop_external(cls, executor) -> None:
        await bridge.stop(executor)

    async def launch(self, prompt: str) -> AgentRunResult:
        cfg: MiniSweAgentConfig = self.config
        work = Path(self.executor.work_dir)
        private = work / "_mini_options.json"
        api_key = cfg.api_key or self.executor.env.get(cfg.key_env) or os.getenv(cfg.key_env)
        secrets = (*secret_values(cfg, self.executor.env), *((api_key,) if api_key else ()))
        started = time.monotonic()
        agent = guest = None
        drains = []
        result = AgentRunResult(status="failed", error="MiniSWE did not finish")
        (work / "messages.jsonl").write_text("")

        async def drain(stream, label):
            with (work / "stderr.log").open("a") as log:
                while line := await stream.readline():
                    log.write(label + redact(line.decode(errors="replace"), secrets))
                    log.flush()

        async def cleanup():
            if agent is not None:
                if agent.returncode is None:
                    agent.terminate()
                try:
                    await asyncio.wait_for(agent.wait(), 3)
                except TimeoutError:
                    agent.kill()
                    await agent.wait()
            await bridge.stop(self.executor)
            if guest is not None:
                if guest.stdin:
                    guest.stdin.close()
                try:
                    await asyncio.wait_for(guest.wait(), 5)
                except TimeoutError:
                    guest.kill()
                    await guest.wait()
            await asyncio.gather(*drains)

        try:
            guest, ready = await bridge.start(self.executor)
            drains.append(asyncio.create_task(drain(guest.stderr, "[guest] ")))
            write_private_json(work / "task_environment.json", ready)
            options = {
                **dataclasses.asdict(cfg), "work_dir": str(work), "prompt": prompt,
                "api_key": api_key,
                "platform": ready["platform"], "task_environment": ready["environment"],
            }
            write_private_json(private, options)
            home = work / "mini-home"
            home.mkdir(exist_ok=True)
            # 只向宿主 harness 传递网络/证书设置；密钥通过只读一次的私有文件传入。
            allowed = {"PATH", "LANG", "LC_ALL", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"}
            env = {k: v for k, v in os.environ.items()
                   if k in allowed or k.lower() in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}}
            env.update(HOME=str(home), MSWEA_GLOBAL_CONFIG_DIR=str(home / "config"),
                       MSWEA_SILENT_STARTUP="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
            agent = await asyncio.create_subprocess_exec(
                str(self._python), "-I", str(Path(__file__).with_name("runner.py")), str(private),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=env, cwd=str(work), limit=16 * 1024 * 1024,
            )
            drains.append(asyncio.create_task(drain(agent.stderr, "[mini] ")))
            while line := await agent.stdout.readline():
                request = json.loads(line)
                if request.get("type") == "result":
                    exit_status = request.get("exit_status")
                    status = "completed" if exit_status == "Submitted" else "failed"
                    result = AgentRunResult(
                        status=status, error=None if status == "completed" else str(request),
                    )
                    break
                if request.get("type") != "execute":
                    raise RuntimeError("Unexpected MiniSWE protocol message")
                guest.stdin.write(json.dumps(request).encode() + b"\n")
                await guest.stdin.drain()
                reply = await asyncio.wait_for(
                    guest.stdout.readline(), float(request["timeout"]) + 10,
                )
                if not reply:
                    raise RuntimeError("Container command broker exited")
                agent.stdin.write(reply)
                await agent.stdin.drain()
            await asyncio.wait_for(agent.wait(), 10)
            result.exit_code = agent.returncode
            if agent.returncode != 0:
                result.status = "failed"
                result.error = result.error or f"MiniSWE exited with code {agent.returncode}"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - deployer failures are recorded in AgentRunResult.
            result = AgentRunResult(status="failed", error=redact(str(exc), secrets))
        finally:
            private.unlink(missing_ok=True)
            cleanup_task = asyncio.create_task(cleanup())
            cancelled = False
            while not cleanup_task.done():
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError:
                    cancelled = True
            cleanup_task.result()
            if cancelled:
                raise asyncio.CancelledError
        result.transcript_path = str(work / "messages.jsonl")
        result.stderr_path = str(work / "stderr.log")
        result.duration_s = time.monotonic() - started
        return result

    @classmethod
    def parse_artifacts(cls, *, work_dir: Path, config, run_result: AgentRunResult,
                        builder: TrajectoryBuilder) -> None:
        parse_messages(work_dir, builder)
