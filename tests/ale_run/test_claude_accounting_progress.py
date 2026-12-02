from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from ale_run.agents.claude_code import deployer as module
from ale_run.agents.claude_code.config import ClaudeCodeConfig
from ale_run.agents.claude_code.progress import ClaudeProgress
from ale_run.base_interface import AgentRunResult, TrajectoryBuilder


def assistant(identity="message-1", usage=None, content=None, **extra):
    return {"type": "assistant", "session_id": "session-1", "message": {
        "id": identity, "usage": usage or {}, "content": content or [],
    }, **extra}


def parse(tmp_path, events):
    (tmp_path / "transcript.jsonl").write_text("\n".join(json.dumps(event) for event in events) + "\n")
    builder = TrajectoryBuilder(agent_name="claude-code", task_path="fixture", variant_index=0)
    module.ClaudeCodeDeployer.parse_artifacts(
        work_dir=tmp_path, config=ClaudeCodeConfig(), builder=builder,
        run_result=AgentRunResult(status="completed", exit_code=0),
    )
    return builder.finalize(reward=None)


def test_split_message_usage_is_counted_once_without_losing_tools_or_reasoning(tmp_path):
    events = [
        assistant(usage={"input_tokens": 100, "output_tokens": 0},
                  content=[{"type": "thinking", "thinking": "reasoning"}]),
        assistant(usage={"input_tokens": 100, "output_tokens": 3},
                  content=[{"type": "text", "text": "explanation"}]),
        assistant(usage={"input_tokens": 100, "output_tokens": 8},
                  content=[{"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {"command": "A"}}]),
        assistant(usage={"input_tokens": 100, "output_tokens": 10},
                  content=[{"type": "tool_use", "id": "tool-2", "name": "Read", "input": {"file_path": "B"}}]),
        {"type": "result", "usage": {"input_tokens": 100, "output_tokens": 10}, "total_cost_usd": .5},
    ]
    trajectory = parse(tmp_path, events)
    assert trajectory.final_metrics.total_input_tokens == 100
    assert trajectory.final_metrics.total_output_tokens == 10
    assert sum(step.metrics.input_tokens or 0 for step in trajectory.steps if step.metrics) == 100
    assert sum(step.metrics.output_tokens or 0 for step in trajectory.steps if step.metrics) == 10
    assert trajectory.steps[0].reasoning == "reasoning"
    assert [call.id for step in trajectory.steps for call in step.tool_calls] == ["tool-1", "tool-2"]
    assert trajectory.final_metrics.total_cost_usd == .5


def test_missing_result_uses_scoped_message_usage_and_marks_cost_unknown(tmp_path):
    trajectory = parse(tmp_path, [
        assistant(usage={"input_tokens": 100, "output_tokens": 7}),
        assistant(usage={"input_tokens": 100, "output_tokens": 9}),
        assistant(usage={"input_tokens": 0, "output_tokens": 0}),
        assistant(usage={"input_tokens": 20, "output_tokens": 2}, parent_tool_use_id="subagent-1"),
        assistant(usage={"input_tokens": 30, "output_tokens": 3}, session_id="other-session"),
    ])
    assert trajectory.final_metrics.total_input_tokens == 150
    assert trajectory.final_metrics.total_output_tokens == 14
    assert trajectory.final_metrics.total_cost_usd is None
    assert trajectory.extra["usage_accounting"]["has_final_result"] is False


def test_final_usage_can_correct_overcount_downward_and_preserve_unreported_fields(tmp_path):
    trajectory = parse(tmp_path, [
        assistant(usage={"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 7}),
        {"type": "result", "usage": {"input_tokens": 80, "cache_read_input_tokens": 0}},
    ])
    assert trajectory.final_metrics.total_input_tokens == 80
    assert trajectory.final_metrics.total_output_tokens == 20
    assert trajectory.final_metrics.total_cache_read_tokens == 0
    assert all((step.metrics.input_tokens or 0) >= 0 for step in trajectory.steps if step.metrics)


def test_late_stream_usage_updates_one_message_owner_and_survives_stale_assistant_usage(tmp_path):
    common = {"type": "stream_event", "session_id": "session-1", "api_message_id": "message-1"}
    trajectory = parse(tmp_path, [
        {**common, "event": {"type": "message_start", "message": {
            "id": "message-1", "usage": {"input_tokens": 0, "output_tokens": 0}}}},
        assistant(usage={"input_tokens": 0, "output_tokens": 0}),
        {**common, "event": {"type": "message_delta", "usage": {"input_tokens": 1234, "output_tokens": 56}}},
        assistant(usage={"input_tokens": 0, "output_tokens": 0}),
    ])
    assert trajectory.final_metrics.total_input_tokens == 1234
    assert trajectory.final_metrics.total_output_tokens == 56
    assert trajectory.steps[0].metrics.input_tokens == 1234
    assert trajectory.steps[1].metrics is None


def test_unidentified_messages_are_not_silently_merged(tmp_path):
    trajectory = parse(tmp_path, [assistant(None, {"input_tokens": 10}), assistant(None, {"input_tokens": 10})])
    assert trajectory.final_metrics.total_input_tokens == 20


def test_progress_handles_partial_lines_and_does_not_count_ping_as_content(tmp_path):
    path = tmp_path / "transcript.jsonl"
    partial = json.dumps({"type": "stream_event", "event": {
        "type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "A"}}})
    path.write_text(partial[:40])
    progress = ClaudeProgress(tmp_path)
    progress.poll(path)
    assert progress.offset == 0
    path.write_text(partial + "\n")
    progress.poll(path)
    assert progress.state["phase"] == "thinking"
    content_at = progress.state["last_content_at"]
    with path.open("a") as file:
        file.write(json.dumps({"type": "stream_event", "event": {"type": "ping"}}) + "\n")
    progress.poll(path)
    progress.poll(path)
    assert progress.state["last_content_at"] == content_at
    assert progress.state["transcript_events"] == 2


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable fixture")
async def test_launch_records_thinking_before_result_and_keeps_raw_events(tmp_path, monkeypatch):
    thought = {"type": "stream_event", "event": {"type": "content_block_delta",
               "delta": {"type": "thinking_delta", "thinking": "Working"}}}
    result = {"type": "result", "subtype": "success", "is_error": False, "usage": {"input_tokens": 10}}
    cli = tmp_path / "claude"
    cli.write_text(f"#!{sys.executable}\nimport json, pathlib, time\n"
                   f"print(json.dumps({thought!r}), flush=True)\n"
                   "while not pathlib.Path('release').exists(): time.sleep(.01)\n"
                   f"print(json.dumps({result!r}), flush=True)\n")
    cli.chmod(0o755)
    config = ClaudeCodeConfig(provider="direct", api_key="local-only", otel_enabled=False)
    agent = module.ClaudeCodeDeployer(SimpleNamespace(config=config, work_dir=str(tmp_path), env={}))
    agent._claude_path = str(cli)
    monkeypatch.setattr(module, "_POLL_INTERVAL_S", .01)
    launch = asyncio.create_task(agent.launch("test"))
    try:
        for _ in range(100):
            path = tmp_path / "progress.json"
            if path.exists() and json.loads(path.read_text())["phase"] == "thinking":
                break
            await asyncio.sleep(.01)
        assert json.loads(path.read_text())["phase"] == "thinking" and not launch.done()
        (tmp_path / "release").touch()
        actual = await asyncio.wait_for(launch, 2)
        assert actual.status == "completed"
        state = json.loads(path.read_text())
        assert state["status"] == "completed" and state["transcript_events"] == 2
        raw = [json.loads(line) for line in (tmp_path / "transcript.jsonl").read_text().splitlines()]
        assert raw == [thought, result]
        assert "progress.jsonl" in agent.hot_artifacts
        assert "--include-partial-messages" in agent._build_argv(claude_path=str(cli), cfg=config, mcp_config="test")
    finally:
        if not launch.done():
            launch.cancel()
        await asyncio.gather(launch, return_exceptions=True)


async def test_spawn_failure_is_not_left_as_running_progress(tmp_path):
    config = ClaudeCodeConfig(provider="direct", api_key="local-only", otel_enabled=False)
    agent = module.ClaudeCodeDeployer(SimpleNamespace(config=config, work_dir=str(tmp_path), env={}))
    agent._claude_path = str(tmp_path / "nonexistent-cli")
    with pytest.raises(FileNotFoundError):
        await agent.launch("test")
    state = json.loads((tmp_path / "progress.json").read_text())
    assert state["status"] == "failed" and state["error_type"] == "FileNotFoundError"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable fixture")
async def test_cli_error_result_cannot_be_marked_completed_on_exit_zero(tmp_path):
    cli = tmp_path / "claude"
    cli.write_text(f"#!{sys.executable}\nprint('{{\"type\":\"result\",\"is_error\":true}}')\n")
    cli.chmod(0o755)
    config = ClaudeCodeConfig(provider="direct", api_key="local-only", otel_enabled=False)
    agent = module.ClaudeCodeDeployer(SimpleNamespace(config=config, work_dir=str(tmp_path), env={}))
    agent._claude_path = str(cli)
    result = await agent.launch("test")
    assert result.exit_code == 0 and result.status == "failed"
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "failed"
