"""Opt-in real Docker + official MiniSWE tests, using a local fake model API."""
import json
import os
import shlex
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from ale_run.agents.mini_swe_agent.config import MiniSweAgentConfig
from ale_run.agents.mini_swe_agent.deployer import MiniSweAgentDeployer
from ale_run.base_interface import SandboxHandle, TrajectoryBuilder
from ale_run.executors.local import LocalExecutor


@pytest.fixture
def sandbox():
    image = os.getenv("ALE_MINI_TEST_IMAGE")
    if not image:
        pytest.skip("Set ALE_MINI_TEST_IMAGE to a prepared local ALE image; never auto-pull")
    subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=True)
    container = subprocess.check_output([
        "docker", "run", "-d", "--cpus", "1", "--memory", "2g", "--memory-swap", "2g",
        "--entrypoint", "/bin/sleep", image, "600",
    ], text=True).strip()
    try:
        yield SandboxHandle(
            id=container, endpoint="unused", os="linux", work_dir_base="/tmp",
            task_data_root="/tmp/task-data", node="/usr/local/bin/node",
            python="/opt/ale-run/.venv/bin/python", mcp_server_dir="/unused",
            metadata={"provider": "docker", "container_id": container},
        )
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=True)


@pytest.fixture
def model_server():
    state = SimpleNamespace(commands=[], requests=[], key="mini-test-private-key",
                            textbased=False, unauthorized=False)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            index = len(state.requests)
            state.requests.append(request)
            if state.unauthorized:
                data = json.dumps({"error": {"message": "Invalid API key " + state.key,
                                            "type": "authentication_error"}}).encode()
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            command = state.commands[min(index, len(state.commands) - 1)]
            response = {
                "id": f"chat-{index}", "object": "chat.completion", "created": 1,
                "model": "test-model", "choices": [{"index": 0, "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": "Perform the requested task.",
                        "tool_calls": [{"id": f"call-{index}", "type": "function", "function": {
                            "name": "bash", "arguments": json.dumps({"command": command}),
                        }}]}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 3,
                          "total_tokens": 23, "prompt_tokens_details": {"cached_tokens": 8}},
            }
            if state.textbased:
                response["choices"][0].update(finish_reason="stop", message={
                    "role": "assistant",
                    "content": f"THOUGHT: Execute the command.\n```mswea_bash_command\n{command}\n```",
                })
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{server.server_port}/v1"
    yield state
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def task_command(sandbox, command):
    return subprocess.check_output([
        "docker", "exec", sandbox.id, "/bin/bash", "-c", command,
    ], text=True)


def config(server):
    python = os.getenv("ALE_MINI_TEST_PYTHON")
    if not python or not Path(python).exists():
        pytest.skip("Set ALE_MINI_TEST_PYTHON to the isolated MiniSWE 2.4.6 interpreter")
    return MiniSweAgentConfig(
        model="openai/test-model", base_url=server.url, api_key=server.key,
        host_python=python, model_kwargs={"reasoning_effort": "high", "max_tokens": 128},
    )


async def test_real_mini_runs_only_in_existing_task_container(
    sandbox, model_server, tmp_path, monkeypatch,
):
    monkeypatch.setenv("VIRTUAL_ENV", "/host/harness-not-for-task")
    monkeypatch.setenv("PYTHONPATH", "/host/harness-support-not-for-task")
    target = tmp_path / "container-only" / "result.json"
    probe = (
        "import sys,os,json,importlib.util; print(json.dumps({"
        "'python':sys.executable,'prefix':sys.prefix,'path':os.environ.get('PATH'),"
        "'venv':os.environ.get('VIRTUAL_ENV'),'pythonpath':os.environ.get('PYTHONPATH'),"
        "'miniswe':importlib.util.find_spec('minisweagent') is not None}))"
    )
    baseline = json.loads(task_command(sandbox, "python3 -c " + shlex.quote(probe)))
    model_server.commands = [
        f"mkdir -p {shlex.quote(str(target.parent))} && python3 -c {shlex.quote(probe)} > {shlex.quote(str(target))}",
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    ]
    cfg = config(model_server)
    work = tmp_path / "run"
    executor = LocalExecutor(config=cfg, sandbox=sandbox, work_dir=str(work))
    result = await executor.run_deployer(
        deployer_cls=MiniSweAgentDeployer, prompt="Write the requested result file.", timeout_s=60,
    )
    assert result.status == "completed", (result, (work / "_entry.log").read_text())
    assert not target.exists(), "The model action ran on the host"
    actual = json.loads(task_command(sandbox, "cat " + shlex.quote(str(target))))
    assert actual == baseline
    assert json.loads(task_command(sandbox, "python3 -c " + shlex.quote(probe))) == baseline
    assert model_server.requests[0]["reasoning_effort"] == "high"
    assert [t["function"]["name"] for t in model_server.requests[0]["tools"]] == ["bash"]
    assert json.loads((work / "guest_cleanup.json").read_text())["stopped"]
    assert not (work / "_mini_options.json").exists()
    for name in ("messages.jsonl", "mini.traj.json", "stderr.log", "_spec.json"):
        assert model_server.key not in (work / name).read_text(), name
    builder = TrajectoryBuilder(agent_name="mini_swe_agent", model=cfg.model,
                                task_path="demo/hello", variant_index=0)
    MiniSweAgentDeployer.parse_artifacts(work_dir=work, config=cfg,
                                       run_result=result, builder=builder)
    trajectory = builder.finalize(reward=None)
    assert trajectory.extra["mini_swe_agent"]["model_calls"] == 2
    assert trajectory.final_metrics.total_input_tokens == 24
    assert trajectory.final_metrics.total_cache_read_tokens == 16
    assert trajectory.final_metrics.total_output_tokens == 6


async def test_wall_timeout_reclaims_remote_detached_children(sandbox, model_server, tmp_path):
    root = "/tmp/mini-timeout-test"
    model_server.commands = [
        (f"mkdir -p {root}; setsid sleep 120 > /dev/null 2>&1 < /dev/null & "
         f"echo $! > {root}/background.pid; sleep 120"),
    ]
    cfg = config(model_server)
    cfg.command_timeout_s = 120
    work = tmp_path / "timeout-run"
    executor = LocalExecutor(config=cfg, sandbox=sandbox, work_dir=str(work))
    result = await executor.run_deployer(
        deployer_cls=MiniSweAgentDeployer, prompt="Run the test command.", timeout_s=8,
    )
    assert model_server.requests, (work / "_entry.log").read_text()
    assert result.status == "timeout", result
    assert json.loads((work / "guest_cleanup.json").read_text())["stopped"]
    pid = task_command(sandbox, f"cat {root}/background.pid").strip()
    check = task_command(sandbox, f"if kill -0 {int(pid)} 2>/dev/null; then echo alive; else echo gone; fi")
    assert check.strip() == "gone"


async def test_native_textbased_mode(sandbox, model_server, tmp_path):
    model_server.textbased = True
    model_server.commands = ["printf 'text-mode-ok'", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
    cfg = config(model_server)
    cfg.model_class = "litellm_textbased"
    executor = LocalExecutor(config=cfg, sandbox=sandbox, work_dir=str(tmp_path))
    result = await executor.run_deployer(
        deployer_cls=MiniSweAgentDeployer, prompt="Run the test.", timeout_s=60,
    )
    assert result.status == "completed", result
    assert "tools" not in model_server.requests[0]
    assert "text-mode-ok" in (tmp_path / "messages.jsonl").read_text()


async def test_api_failure_preserves_logs_and_redacts_key(sandbox, model_server, tmp_path):
    model_server.unauthorized = True
    executor = LocalExecutor(config=config(model_server), sandbox=sandbox, work_dir=str(tmp_path))
    result = await executor.run_deployer(
        deployer_cls=MiniSweAgentDeployer, prompt="Run the test.", timeout_s=60,
    )
    assert result.status == "failed"
    assert "AuthenticationError" in result.error
    assert len(model_server.requests) == 1
    assert json.loads((tmp_path / "guest_cleanup.json").read_text())["stopped"]
    for name in ("messages.jsonl", "mini.traj.json", "stderr.log", "_entry.log", "_result.json"):
        assert model_server.key not in (tmp_path / name).read_text(), name
