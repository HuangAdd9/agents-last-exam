"""Convert MiniSWE's native messages to ALE steps, retaining raw model usage."""
from __future__ import annotations

import json
from pathlib import Path

from ale_run.base_interface import ContentPart, Observation, StepMetrics, ToolCall, ToolResult


def parse_messages(work_dir: Path, builder) -> None:
    transcript = work_dir / "messages.jsonl"
    if not transcript.exists():
        builder.add_step("system", message="MiniSWE transcript is missing")
        return
    calls = []
    model_calls = 0
    for line in transcript.read_text().splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            # 超时可能打断最后一行；保留此前已落盘的模型调用。
            continue
        role = message.get("role")
        extra = message.get("extra") or {}
        content = message.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False) if content is not None else None
        billed_format_error = role == "user" and extra.get("interrupt_type") == "FormatError" and "response" in extra
        if role == "assistant" or billed_format_error:
            model_calls += 1
            calls = [ToolCall(id=action.get("tool_call_id") or f"mini-{model_calls}-{i}",
                              name="bash", arguments={"command": action["command"]})
                     for i, action in enumerate(extra.get("actions", []))]
            response = extra.get("response") if isinstance(extra.get("response"), dict) else {}
            response = response or {}
            usage = response.get("usage") or {}
            reply = ((response.get("choices") or [{}])[0].get("message") or {})
            if billed_format_error:
                content = reply.get("content")
            details = usage.get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens", 0) or 0
            cost = extra.get("cost")
            if not cost:
                builder.mark_cost_unavailable()
            builder.add_step(
                "agent", message=content, reasoning=message.get("reasoning_content") or reply.get("reasoning_content"),
                tool_calls=calls,
                metrics=StepMetrics(
                    input_tokens=max(0, usage["prompt_tokens"] - cached) if "prompt_tokens" in usage else None,
                    output_tokens=usage.get("completion_tokens"), cache_read_tokens=cached,
                    cost_usd=cost if cost else None,
                ), extra={"raw_usage": usage, "format_error": billed_format_error},
            )
        if role == "tool" or (role == "user" and "returncode" in extra):
            call_id = message.get("tool_call_id") or (calls.pop(0).id if calls else "unknown")
            builder.add_step("environment", observation=Observation(results=[ToolResult(
                tool_call_id=call_id, is_error=extra.get("returncode", 0) != 0,
                content=[ContentPart(type="text", text=content or "")],
            )]))
        elif role in {"system", "exit"} or (role == "user" and extra.get("interrupt_type")):
            builder.add_step("system", message=content, extra={"mini_role": role})
        # 初始 user 题面由 ALE 生命周期写入，不在这里重复添加。
    builder.trajectory.extra["mini_swe_agent"] = {"model_calls": model_calls}
