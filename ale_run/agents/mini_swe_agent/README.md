# Mini-SWE-Agent

MiniSWE 2.4.6 在宿主独立 Python 环境运行，只提供 bash 动作，不接入 CUA 工具。
命令通过 `docker exec` 送入 ALE 已创建的 Linux 任务容器，不创建第二个任务容器。
镜像中的 Python、依赖、PATH 和任务数据保持原样；容器内只写入标准库命令代理。

实验配置选择：

```yaml
agents:
  - configs/agents/mini_swe_agent.yaml
environment: configs/environments/docker.yaml
```

先修改 agent YAML 的 `model`，设置 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`，再运行：

```bash
uv run python -m ale_run run my_experiment.yaml --dry-run
uv run python -m ale_run run my_experiment.yaml
```

默认用宿主机的 `uv` 准备 `~/.cache/ale/mini-swe-agent/2.4.6`；也可把
`host_python` 指向已安装 MiniSWE 2.4.6、LiteLLM 1.105.2 的独立宿主虚拟环境。
这些依赖不会安装到 ALE 的 Python 或任务镜像。

`model_class: litellm` 使用原生 bash 工具调用；`litellm_textbased` 使用 MiniSWE
原生文本动作格式。`model_kwargs` 原样传给模型，不转换 reasoning effort 档位。
每个 agent 使用单连接 HTTP 连接池，并启用 TCP keepalive：空闲 30 秒后探测，
间隔 10 秒，最多 3 次；实际请求超时可由 `model_kwargs.timeout` 设置。
`max_turns: -1` 表示不限模型调用次数，整题超时仍由 ALE 控制。

原始消息逐条保存到 `messages.jsonl`，完整 MiniSWE 记录保存到 `mini.traj.json`，
并转换为 ALE 轨迹。`task_environment.json` 记录任务环境指纹，
`guest_cleanup.json` 记录派生进程回收确认。宿主执行器在评分前再次检查回收状态；
无法确认时停止评分。真实密钥不写入这些轨迹或日志。

单条命令输出超过 1 MB 时保留首尾各 500 KB，并明确标记中间截断。
