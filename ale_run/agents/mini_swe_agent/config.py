"""MiniSWE 的宿主运行参数；任务环境仍由 ALE 管理。"""
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass
class MiniSweAgentConfig:
    name: ClassVar[str] = "mini_swe_agent"
    model: str = "openai/your-model"
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    key_env: str = "OPENAI_API_KEY"
    model_class: str = "litellm"
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    max_turns: int = -1
    command_timeout_s: int = 120
    cwd: str = "/"
    # 如已手动安装 MiniSWE，可指定宿主虚拟环境的 Python，仍会校验版本。
    host_python: str | None = None
    cli_version: str = "2.4.6"

    def __post_init__(self) -> None:
        if self.cli_version != "2.4.6":
            raise ValueError("此适配器仅验收了 mini-swe-agent==2.4.6")
        if self.max_turns != -1 and self.max_turns <= 0:
            raise ValueError("max_turns 必须为 -1 或正整数")
        if self.command_timeout_s <= 0:
            raise ValueError("command_timeout_s 必须为正整数")
        if not self.cwd.startswith("/"):
            raise ValueError("cwd 必须是容器内的绝对路径")
        if self.model_class not in {"litellm", "litellm_textbased"}:
            raise ValueError("model_class 必须是 litellm 或 litellm_textbased")
        if {"api_key", "api_base", "base_url"} & self.model_kwargs.keys():
            raise ValueError("API 地址与密钥请使用 base_url、api_key 字段")
