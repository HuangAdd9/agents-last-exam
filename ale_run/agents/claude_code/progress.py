"""Small runtime progress snapshots alongside the unmodified CLI transcript."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime


class ClaudeProgress:
    def __init__(self, work_dir):
        self.path = work_dir / "progress.json"
        self.log = work_dir / "progress.jsonl"
        self.offset = 0
        self.result = None
        self.pending_tools = set()
        self.state = {
            "schema_version": 1, "status": "running", "phase": "starting",
            "transcript_events": 0, "stream_events": 0, "last_event_at": None,
            "last_content_at": None, "last_tool_result_at": None,
        }

    def poll(self, transcript):
        changed = False
        with transcript.open("rb") as file:
            file.seek(self.offset)
            while line := file.readline():
                if not line.endswith(b"\n"):
                    break
                self.offset = file.tell()
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                now = datetime.now(UTC).isoformat()
                self.state["last_event_at"] = now
                self.state["transcript_events"] += 1
                kind = event.get("type")
                if kind == "stream_event":
                    self.state["stream_events"] += 1
                    data = event.get("event") or {}
                    delta = data.get("delta") or {}
                    if delta.get("type") in {"thinking_delta", "text_delta", "input_json_delta"}:
                        field = {"thinking_delta": "thinking", "text_delta": "text",
                                 "input_json_delta": "partial_json"}[delta["type"]]
                        if delta.get(field):
                            self.state["last_content_at"] = now
                            self.state["phase"] = {"thinking_delta": "thinking", "text_delta": "writing",
                                                   "input_json_delta": "preparing_tool"}[delta["type"]]
                    elif data.get("type") == "message_start":
                        self.state["phase"] = "waiting_content"
                elif kind in {"assistant", "user"}:
                    for block in (event.get("message") or {}).get("content") or []:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "tool_use":
                            self.pending_tools.add(block.get("id"))
                            self.state["phase"] = "running_tool"
                        elif block.get("type") == "tool_result":
                            self.pending_tools.discard(block.get("tool_use_id"))
                            self.state["last_tool_result_at"] = now
                            self.state["phase"] = "running_tool" if self.pending_tools else "waiting_model"
                        elif block.get("type") in {"text", "thinking"} and block.get(block["type"]):
                            self.state["last_content_at"] = now
                elif kind == "result":
                    self.result = event
                    self.state["status"] = "failed" if event.get("is_error") else "completed"
                    self.state["phase"] = "result_received"
                changed = True
        if changed:
            self.write()

    def write(self):
        self.state["updated_at"] = datetime.now(UTC).isoformat()
        self.state["pending_tool_ids"] = sorted(x for x in self.pending_tools if x)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.state, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)
        with self.log.open("a", encoding="utf-8") as file:
            file.write(json.dumps(self.state, ensure_ascii=False) + "\n")

    def finish(self, status):
        self.state.update(status=status, phase="finished")
        self.write()
