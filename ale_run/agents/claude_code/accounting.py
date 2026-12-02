"""Account cumulative Claude usage once per scoped API message."""
from __future__ import annotations

from ale_run.base_interface import StepMetrics

TOKEN_FIELDS = {
    "input_tokens": "input_tokens", "output_tokens": "output_tokens",
    "cache_read_input_tokens": "cache_read_tokens",
    "cache_creation_input_tokens": "cache_creation_tokens",
}


class MessageUsage:
    def __init__(self):
        self.values = {}
        self.ranks = {}
        self.owners = {}
        self.active = {}
        self.anonymous = 0

    def observe(self, event, step=None):
        scope = (event.get("session_id"), event.get("parent_tool_use_id"))
        if event.get("type") == "stream_event":
            stream = event.get("event") or {}
            if not isinstance(stream, dict):
                return
            if stream.get("type") == "message_start":
                message = stream.get("message") or {}
                identity = message.get("id") or event.get("api_message_id")
                self.active[scope] = identity
                usage, rank = message.get("usage") or {}, 1
            elif stream.get("type") == "message_delta":
                identity = event.get("api_message_id") or self.active.get(scope)
                usage, rank = stream.get("usage") or {}, 3
            else:
                return
        else:
            message = event.get("message") or {}
            identity, usage, rank = message.get("id"), message.get("usage") or {}, 2
        if not identity:
            if step is None:
                return
            self.anonymous += 1
            identity = f"anonymous-{self.anonymous}"
        key = (*scope, identity)
        values = self.values.setdefault(key, {})
        ranks = self.ranks.setdefault(key, {})
        if step is not None:
            step.extra.update(message_id=identity, parent_tool_use_id=scope[1])
            if key not in self.owners:
                self.owners[key] = step
            step.metrics = None
        for source, target in TOKEN_FIELDS.items():
            value = usage.get(source)
            if type(value) is int and value >= 0 and rank >= ranks.get(target, 0):
                if rank < 3 and rank == ranks.get(target):
                    value = max(value, values.get(target, 0))
                values[target], ranks[target] = value, rank
        if owner := self.owners.get(key):
            owner.metrics = StepMetrics(**values)

    def totals(self):
        totals = {}
        for usage in self.values.values():
            for name, value in usage.items():
                totals[name] = totals.get(name, 0) + value
        return totals
