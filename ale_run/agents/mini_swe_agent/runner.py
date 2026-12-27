"""Isolated MiniSWE worker. Stdout/stdin carry command requests, never a host shell."""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path


def redact(value, secrets):
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
    elif isinstance(value, list):
        value = [redact(item, secrets) for item in value]
    elif isinstance(value, dict):
        value = {key: "[REDACTED]" if key.lower() in {"api_key", "authorization"}
                 else redact(item, secrets) for key, item in value.items()}
    return value


def make_http_client():
    import socket

    import httpx

    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1,
                         keepalive_expiry=120)
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (("TCP_KEEPIDLE", 30), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 3)):
        if hasattr(socket, name):
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    # HTTP 连接复用与 TCP 存活探测分别设置，长推理期间也能探测断开的连接。
    return httpx.Client(
        transport=httpx.HTTPTransport(retries=0, limits=limits, socket_options=options),
        timeout=httpx.Timeout(600, connect=15), follow_redirects=True,
    )


def main() -> None:
    transport = sys.stdout
    source = Path(sys.argv[1])
    options = json.loads(source.read_text())
    source.unlink()
    work = Path(options["work_dir"])
    secrets = [options["api_key"]] if options.get("api_key") else []

    def send(message):
        transport.write(json.dumps(message) + "\n")
        transport.flush()

    # 库的进度输出走 stderr，协议单独保留 stdout。
    with contextlib.redirect_stdout(sys.stderr), contextlib.ExitStack() as resources:
        import litellm
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.config import builtin_config_dir, get_config_from_spec
        from minisweagent.environments.local import LocalEnvironment
        from minisweagent.models import get_model

        litellm.client_session = resources.enter_context(make_http_client())

        class AleEnvironment(LocalEnvironment):
            def execute(self, action, cwd="", *, timeout=None):
                send({"type": "execute", "command": action["command"],
                      "cwd": cwd or self.config.cwd,
                      "timeout": timeout or self.config.timeout})
                response = sys.stdin.readline()
                if not response:
                    raise RuntimeError("ALE command transport closed")
                result = json.loads(response)
                if result.get("fatal"):
                    raise RuntimeError(result["fatal"])
                self._check_finished(result)
                return result

            def get_template_vars(self, **kwargs):
                return {**self.config.model_dump(), **options["platform"], **kwargs}

            def serialize(self):
                return {"info": {"environment": "ALE existing Docker sandbox",
                                 "task_environment": options["task_environment"]}}

        class LoggedAgent(DefaultAgent):
            def add_messages(self, *messages):
                result = super().add_messages(*messages)
                with (work / "messages.jsonl").open("a") as stream:
                    for message in messages:
                        stream.write(json.dumps(redact(message, secrets)) + "\n")
                return result

            def save(self, path, *extra_dicts):
                data = redact(self.serialize(*extra_dicts), secrets)
                if path:
                    path = Path(path)
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(data, indent=2))
                    temporary.replace(path)
                return data

        preset = "mini_textbased.yaml" if options["model_class"] == "litellm_textbased" else "mini.yaml"
        settings = get_config_from_spec(builtin_config_dir / preset)
        settings["agent"].pop("mode", None)
        settings["agent"].update(
            step_limit=0 if options["max_turns"] == -1 else options["max_turns"],
            cost_limit=0, output_path=work / "mini.traj.json",
        )
        kwargs = dict(settings["model"].get("model_kwargs", {}))
        kwargs.update(options["model_kwargs"])
        if options.get("base_url"):
            kwargs["api_base"] = options["base_url"]
        if options.get("api_key"):
            kwargs["api_key"] = options["api_key"]
        model = get_model(options["model"], {
            **settings["model"], "model_class": options["model_class"],
            "cost_tracking": "ignore_errors", "model_kwargs": kwargs,
        })
        agent = LoggedAgent(model, AleEnvironment(cwd=options["cwd"],
                            timeout=options["command_timeout_s"]), **settings["agent"])
        try:
            result = agent.run(options["prompt"])
        except Exception as exc:  # noqa: BLE001 - preserve arbitrary provider failures in artifacts.
            result = {"exit_status": type(exc).__name__, "error": str(exc)}
        finally:
            agent.save(work / "mini.traj.json")
        send({"type": "result", **redact(result, secrets)})


if __name__ == "__main__":
    main()
