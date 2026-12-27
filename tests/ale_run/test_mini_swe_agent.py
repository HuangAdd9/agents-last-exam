import inspect
import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ale_run.agents.mini_swe_agent import bridge
from ale_run.agents.mini_swe_agent.deployer import MiniSweAgentDeployer
from ale_run.agents.mini_swe_agent.runner import make_http_client
from ale_run.agents.mini_swe_agent.trajectory import parse_messages
from ale_run.base_interface import TrajectoryBuilder
from ale_run.executors._sandbox_entry import _LinuxProcessTree
from ale_run.executors.local import LocalExecutor
from ale_run.orchestration.factory import AGENT_REGISTRY


def builder():
    return TrajectoryBuilder(agent_name="mini_swe_agent", model="test", task_path="demo/hello",
                             variant_index=0)


def test_registry_and_host_executor():
    assert AGENT_REGISTRY["mini_swe_agent"] is MiniSweAgentDeployer
    assert MiniSweAgentDeployer.supported_executors == {"local"}
    assert MiniSweAgentDeployer.default_executor == "local"


def test_http_connections_reuse_socket_and_enable_tcp_keepalive():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with make_http_client() as client:
            sockets = []
            for _ in range(2):
                with client.stream("GET", f"http://127.0.0.1:{server.server_port}") as response:
                    stream = response.extensions["network_stream"]
                    active = stream.get_extra_info("socket")
                    assert active.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
                    for name, value in (("TCP_KEEPIDLE", 30), ("TCP_KEEPINTVL", 10),
                                        ("TCP_KEEPCNT", 3)):
                        if hasattr(socket, name):
                            assert active.getsockopt(socket.IPPROTO_TCP, getattr(socket, name)) == value
                    sockets.append(active.getsockname())
                    assert response.read() == b"OK"
            assert sockets[0] == sockets[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


async def test_bridge_rejects_host_execution_fallback(tmp_path):
    sandbox = SimpleNamespace(is_linux=True, metadata={"provider": "qemu"})
    with pytest.raises(ValueError, match="Docker"):
        await bridge.start(SimpleNamespace(sandbox=sandbox, work_dir=str(tmp_path)))


async def test_external_stop_failure_blocks_reference_barrier(tmp_path):
    executor = LocalExecutor(config=None, sandbox=None, work_dir=str(tmp_path))
    executor._supervisor = SimpleNamespace(poll=lambda: 0)
    executor._external_stop = AsyncMock(side_effect=RuntimeError("guest still running"))
    (tmp_path / "_stopped.json").write_text(json.dumps({
        "run_token": executor._run_token, "stopped": True,
    }))
    with pytest.raises(RuntimeError, match="termination unconfirmed"):
        await executor.stop_deployer()
    executor._external_stop.assert_awaited_once_with(executor)


def test_parse_native_tools_usage_and_partial_transcript(tmp_path):
    messages = [
        {"role": "system", "content": "native system"},
        {"role": "user", "content": "initial task"},
        {"role": "assistant", "content": None, "reasoning_content": "think",
         "extra": {"actions": [{"tool_call_id": "call-a", "command": "pwd"}],
                   "cost": .25, "response": {"usage": {
                       "prompt_tokens": 20, "completion_tokens": 3,
                       "prompt_tokens_details": {"cached_tokens": 8},
                   }}}},
        {"role": "tool", "tool_call_id": "call-a", "content": "output",
         "extra": {"returncode": 1}},
        {"role": "exit", "content": "done"},
    ]
    (tmp_path / "messages.jsonl").write_text(
        "\n".join(json.dumps(m) for m in messages) + '\n{"role":',
    )
    b = builder()
    parse_messages(tmp_path, b)
    trajectory = b.finalize(reward=None)
    assert [s.source for s in trajectory.steps] == ["system", "agent", "environment", "system"]
    agent = trajectory.steps[1]
    assert agent.reasoning == "think"
    assert agent.tool_calls[0].arguments == {"command": "pwd"}
    assert trajectory.steps[2].observation.results[0].tool_call_id == "call-a"
    assert trajectory.steps[2].observation.results[0].is_error
    assert trajectory.final_metrics.total_input_tokens == 12
    assert trajectory.final_metrics.total_cache_read_tokens == 8
    assert trajectory.final_metrics.total_output_tokens == 3
    assert trajectory.final_metrics.total_cost_usd == .25


def test_unknown_cost_remains_unknown(tmp_path):
    (tmp_path / "messages.jsonl").write_text(json.dumps({
        "role": "assistant", "content": "unknown cost", "extra": {"cost": 0},
    }) + "\n")
    b = builder()
    parse_messages(tmp_path, b)
    assert b.finalize(reward=None).final_metrics.total_cost_usd is None


def test_billed_format_error_keeps_response_tokens(tmp_path):
    message = {"role": "user", "content": "No tool calls found", "extra": {
        "interrupt_type": "FormatError", "cost": .1,
        "response": {"choices": [{"message": {"content": "Malformed answer"}}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
    }}
    (tmp_path / "messages.jsonl").write_text(json.dumps(message) + "\n")
    b = builder()
    parse_messages(tmp_path, b)
    trajectory = b.finalize(reward=None)
    assert [s.source for s in trajectory.steps] == ["agent", "system"]
    assert trajectory.steps[0].message == "Malformed answer"
    assert trajectory.final_metrics.total_input_tokens == 10
    assert trajectory.final_metrics.total_output_tokens == 2
    assert trajectory.final_metrics.total_cost_usd == .1


@pytest.fixture
def guest(tmp_path):
    from ale_run.agents.mini_swe_agent import guest as module
    root = tmp_path / "broker"
    root.mkdir()
    (root / "guest.py").write_text(Path(module.__file__).read_text())
    (root / "supervision.py").write_text(
        "import ctypes,os,signal,time\nfrom pathlib import Path\n"
        "_PROCESS_STOP_TIMEOUT_S=5\n" + inspect.getsource(_LinuxProcessTree),
    )
    env = {**os.environ, "PATH": "/usr/bin:/bin", "VIRTUAL_ENV": "/task/original"}
    process = subprocess.Popen(
        [sys.executable, "-I", str(root / "guest.py"), "--serve", str(root)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env,
    )
    ready = json.loads(process.stdout.readline())
    yield root, process, ready
    if process.poll() is None:
        process.stdin.close()
        process.wait(timeout=10)
    assert process.returncode == 0, process.stderr.read()


def execute(guest, command, timeout=3):
    root, process, _ready = guest
    process.stdin.write(json.dumps({"type": "execute", "command": command,
                                   "cwd": str(root), "timeout": timeout}) + "\n")
    process.stdin.flush()
    return json.loads(process.stdout.readline())


def test_guest_preserves_task_environment_and_new_shell(guest):
    root, _process, ready = guest
    assert ready["environment"]["PATH"] == "/usr/bin:/bin"
    assert ready["environment"]["VIRTUAL_ENV"] == "/task/original"
    assert execute(guest, "printf '%s' \"$VIRTUAL_ENV\"")["output"] == "/task/original"
    execute(guest, "export ONLY_THIS_ACTION=1; cd /tmp")
    result = execute(guest, 'printf "%s|%s" "$PWD" "${ONLY_THIS_ACTION-unset}"')
    assert result["output"] == str(root) + "|unset"


def test_guest_timeout_kills_command_group(guest):
    result = execute(guest, "sleep 20", timeout=.05)
    assert result["returncode"] == 124
    assert "timed out" in result["exception_info"]


def test_large_command_output_preserves_tail(guest):
    result = execute(guest, "head -c 1100000 /dev/zero | tr '\\0' x; printf TAIL_MARKER")
    assert result["output"].endswith("TAIL_MARKER")
    assert "[output middle truncated]" in result["output"]
    assert len(result["output"]) < 1_001_000


def test_guest_reclaims_detached_background_before_stop_confirmation(guest):
    root, process, _ready = guest
    result = execute(guest, "setsid /bin/sleep 60 >/dev/null 2>&1 < /dev/null & echo $!")
    pid = int(result["output"].strip())
    os.kill(pid, 0)
    stop = subprocess.run([sys.executable, "-I", str(root / "guest.py"), "--stop", str(root)],
                          capture_output=True, text=True, timeout=10, check=True)
    assert json.loads(stop.stdout)["stopped"]
    process.wait(timeout=5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_stop_does_not_treat_docker_outage_as_cleanup(tmp_path, monkeypatch):
    (tmp_path / "guest.json").write_text(json.dumps({
        "staged": True, "container": "existing", "root": "/tmp/run", "python": "/python",
    }))
    monkeypatch.setattr(bridge, "docker", AsyncMock(side_effect=RuntimeError("daemon offline")))
    with pytest.raises(RuntimeError, match="daemon offline"):
        await bridge.stop(SimpleNamespace(work_dir=str(tmp_path)))


async def test_stop_allows_removed_task_container(tmp_path, monkeypatch):
    (tmp_path / "guest.json").write_text(json.dumps({
        "staged": True, "container": "existing", "root": "/tmp/run", "python": "/python",
    }))
    monkeypatch.setattr(bridge, "docker", AsyncMock(side_effect=RuntimeError("No such object")))
    await bridge.stop(SimpleNamespace(work_dir=str(tmp_path)))
    assert json.loads((tmp_path / "guest_cleanup.json").read_text())["stopped"]
