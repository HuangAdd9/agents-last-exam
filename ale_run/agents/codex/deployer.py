"""CodexDeployer drives a pinned fork or official OpenAI Codex CLI.

The deployer ensures the running ``codex`` is exactly the pinned fork build
(``CodexConfig.fork_version``): it compares ``codex --version`` and overlays the
fork native binary from a GitHub Release when missing/stale/stock (installing
stock from NPM first if nothing is on PATH), else skips the download. The fork =
openai/codex ``main`` + Windows ``apply_patch.exe`` fix + OpenRouter MCP
adaptation (see CodexConfig).
An empty ``fork_version`` selects the official npm ``cli_version`` instead.

OpenRouter routing: ``OPENROUTER_API_KEY`` + ``config.toml`` with
``model_provider = "openrouter"`` and a custom model_providers block. Direct
routing: ``OPENAI_API_KEY`` → ``CODEX_API_KEY`` (non-default models via a supplied
model catalog). ChatGPT routing writes a transient OAuth ``auth.json`` into an
isolated run-level ``CODEX_HOME``.

MCP config at ``~/.codex/config.toml``.  Headless via
``--dangerously-bypass-approvals-and-sandbox`` (yolo) or
``--full-auto --sandbox <mode>``.  Output: NDJSON (one JSON object
per line).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import ClassVar

from ale_run.base_interface import (
    AgentRunResult,
    BaseAgentDeployer,
    ContentPart,
    ImageSource,
    Observation,
    StepMetrics,
    ToolCall,
    ToolResult,
    TrajectoryBuilder,
)

from .config import CodexConfig
from .telemetry import CodexOtelCollector, recover_telemetry_artifacts

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 2.0
_TERM_GRACE_S = 2.0

# npm-installed native binary paths (Linux).
# npm 11.x stopped hoisting platform deps so the nested copy is the one
# codex.js's require.resolve actually picks. Both paths are tried for
# replacement; whichever exists gets overwritten.
_VENDOR_BINARY_LINUX_TOPLEVEL = (
    "/usr/local/lib/node_modules/@openai/codex-linux-x64/"
    "vendor/x86_64-unknown-linux-musl/codex/codex"
)
_VENDOR_BINARY_LINUX_NESTED = (
    "/usr/local/lib/node_modules/@openai/codex/node_modules/"
    "@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/codex/codex"
)
# Windows equivalents (used when the sandbox VM is Windows).
_VENDOR_BINARY_WIN_TOPLEVEL = (
    r"C:\Users\User\AppData\Roaming\npm\node_modules\@openai\codex-win32-x64"
    r"\vendor\x86_64-pc-windows-msvc\codex\codex.exe"
)
_VENDOR_BINARY_WIN_NESTED = (
    r"C:\Users\User\AppData\Roaming\npm\node_modules\@openai\codex"
    r"\node_modules\@openai\codex-win32-x64"
    r"\vendor\x86_64-pc-windows-msvc\codex\codex.exe"
)


class CodexDeployer(BaseAgentDeployer):
    """Stdlib-only deployer for the OpenAI ``codex`` CLI."""

    default_executor: ClassVar[str] = "sandbox"
    supported_executors: ClassVar[frozenset[str]] = frozenset({"sandbox"})
    hot_artifacts: ClassVar[tuple[str, ...]] = (
        "transcript.jsonl",
        "stderr.log",
        "otel_requests.jsonl",
    )

    _SESSION_ARTIFACT_DIR: ClassVar[str] = "codex_session"

    @property
    def version(self) -> str | None:
        """Pinned fork or official release verified by ``install()``."""
        cfg: CodexConfig = self.config  # type: ignore[assignment]
        return cfg.fork_version or cfg.cli_version

    # =========================================================================
    # install
    # =========================================================================

    async def install(self) -> None:
        cfg: CodexConfig = self.config  # type: ignore[assignment]
        sandbox = self.executor.sandbox
        self._is_windows = not sandbox.is_linux

        # 1. Ensure node/npm are on PATH (on Windows node ships off PATH;
        # ensure_npm fixes it and also puts the npm-global bin dir on PATH so a
        # baked global ``codex`` resolves via shutil.which).
        from ale_run.agents._bootstrap import ensure_npm
        self._npm_path = await ensure_npm()

        expected_version = cfg.fork_version or cfg.cli_version
        patched_url = (
            cfg.patched_binary_url_windows if self._is_windows
            else cfg.patched_binary_url
        )
        codex_path = shutil.which("codex")
        already_current = bool(codex_path) and await self._version_matches(
            codex_path, expected_version
        )
        need_overlay = bool(cfg.fork_version) and not already_current
        if not codex_path or (not cfg.fork_version and not already_current):
            logger.info(
                "codex: installing @openai/codex@%s via npm ...",
                cfg.cli_version,
            )
            await self._npm_install_codex(cfg.cli_version)
            codex_path = shutil.which("codex")
            if not codex_path:
                raise RuntimeError(
                    "CodexDeployer: 'codex' still not found after "
                    f"npm install -g @openai/codex@{cfg.cli_version}"
                )
        elif already_current:
            logger.info(
                "codex: %s already at pinned %s",
                codex_path, expected_version,
            )
        else:
            logger.info(
                "codex: %s present but not at pinned %s — overlaying fork",
                codex_path, cfg.fork_version,
            )
        self._codex_path = codex_path

        # 2. Overlay the fork native binary when needed (missing/stale/stock).
        if need_overlay:
            if not patched_url:
                raise RuntimeError(
                    "codex: need the fork binary but patched_binary_url is empty "
                    f"(running codex is not pinned {cfg.fork_version})"
                )
            await self._replace_native_binary(patched_url)

        try:
            probe = await asyncio.to_thread(
                subprocess.run,
                [codex_path, "--version"],
                capture_output=True, text=True, timeout=30,
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"codex --version timed out: {e}")
        version_out = (probe.stdout or "").strip()
        logger.info("codex: CLI ok -- %s", version_out)
        if probe.returncode != 0 or version_out != f"codex-cli {expected_version}":
            raise RuntimeError(
                f"codex: installation did not yield pinned {expected_version!r} "
                f"(got {version_out!r}); refusing to run a stale build"
            )
        self.actual_cli_version = version_out.removeprefix("codex-cli ")
        self.cli_source = "fork" if cfg.fork_version else "official"

        # 4. Prepare work directory
        wd = Path(self.executor.work_dir)
        wd.mkdir(parents=True, exist_ok=True)

        # 4b. Ensure the cua MCP bridge is installed at sandbox.mcp_server_dir
        # (idempotent: no-op when prebaked, install when missing).
        from ale_run.agents._bootstrap import ensure_cua_mcp_server
        await ensure_cua_mcp_server(sandbox)

        # 5. Write MCP config (config.toml) for CUA bridge
        await self._write_codex_config(cfg)

    async def _version_matches(self, codex_path: str, version: str) -> bool:
        """True if ``codex --version`` reports the pinned version string."""
        try:
            probe = await asyncio.to_thread(
                subprocess.run,
                [codex_path, "--version"],
                capture_output=True, text=True, timeout=30,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False
        return probe.returncode == 0 and (probe.stdout or "").strip() == f"codex-cli {version}"

    async def _npm_install_codex(self, version: str) -> None:
        """Install Codex CLI globally and retain npm's debug and timing logs."""
        npm = getattr(self, "_npm_path", None) or shutil.which("npm") or "npm"
        pkg = f"@openai/codex@{version}"
        logs_dir = Path(self.executor.work_dir) / "npm-logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        logger.info("codex: npm install logs: %s", logs_dir)
        proxy_url = self.config.proxy_url
        env = None
        if proxy_url:
            env = {
                **os.environ,
                "HTTP_PROXY": proxy_url,
                "HTTPS_PROXY": proxy_url,
                "npm_config_proxy": proxy_url,
                "npm_config_https_proxy": proxy_url,
            }
        proc = await asyncio.to_thread(
            subprocess.run,
            [npm, "install", "-g", "--force", f"--logs-dir={logs_dir}", "--logs-max=10", "--timing", pkg],
            capture_output=True, text=True, timeout=900, env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"npm install -g {pkg} failed (rc={proc.returncode}): "
                f"{(proc.stderr or '')[:500]}"
            )
        logger.info("codex: installed %s via npm", pkg)

        # Ensure npm bin dir is on PATH
        is_windows = getattr(self, "_is_windows", False)
        sep = ";" if is_windows else ":"
        try:
            npm_prefix_proc = await asyncio.to_thread(
                subprocess.run,
                [npm, "prefix", "-g"],
                capture_output=True, text=True, timeout=60 if is_windows else 15,
            )
        except subprocess.TimeoutExpired:
            # Windows bootstrap already adds the default npm bin directory to PATH.
            # install() will still verify the discovered CLI against the pinned version.
            if not is_windows or not shutil.which("codex"):
                raise
            logger.warning("codex: npm prefix lookup timed out; using the CLI on PATH")
            return
        if npm_prefix_proc.returncode == 0:
            prefix = npm_prefix_proc.stdout.strip()
            # Windows drops global shims directly in the prefix; Linux uses bin/
            npm_bin = prefix if is_windows else os.path.join(prefix, "bin")
            if npm_bin and npm_bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{npm_bin}{sep}{os.environ.get('PATH', '')}"

    async def _replace_native_binary(self, url: str) -> None:
        """Download a patched binary from URL and replace the vendor copy.

        Tries both the top-level and nested npm vendor paths. On Linux,
        vendor dirs are typically root-owned, so we stage to /tmp and
        use sudo -n mv if needed.
        """
        # Single source of OS truth: the sandbox flag set in install() (the
        # deployer runs in-VM, so this matches the running platform).
        is_linux = not self._is_windows
        if is_linux:
            vendor_paths = [_VENDOR_BINARY_LINUX_TOPLEVEL, _VENDOR_BINARY_LINUX_NESTED]
        else:
            vendor_paths = [_VENDOR_BINARY_WIN_TOPLEVEL, _VENDOR_BINARY_WIN_NESTED]

        # Download the patched binary to a temp location. mkstemp (not the
        # deprecated mktemp) creates the file atomically with a private name; we
        # close the fd and let curl -o overwrite the path.
        fd, staged = tempfile.mkstemp(prefix="codex-patched-", suffix=".bin")
        os.close(fd)
        try:
            dl = await asyncio.to_thread(
                subprocess.run,
                ["curl", "-fsSL", "-o", staged, url],
                capture_output=True, text=True, timeout=600,
            )
            if dl.returncode != 0:
                logger.warning(
                    "codex: failed to download patched binary from %s (rc=%d): %s",
                    url, dl.returncode, (dl.stderr or "")[:300],
                )
                return
            if not is_linux:
                # Windows: user-owned npm vendor dirs, no sudo/chmod needed.
                replaced = 0
                for vp in vendor_paths:
                    if not os.path.isfile(vp):
                        logger.info("codex: vendor path not present, skipping: %s", vp)
                        continue
                    try:
                        shutil.copyfile(staged, vp)
                        logger.info("codex: replaced vendor binary at %s", vp)
                        replaced += 1
                    except OSError as exc:
                        logger.warning("codex: could not replace %s: %s", vp, exc)
                if replaced == 0:
                    logger.warning("codex: no vendor binaries replaced (Windows)")
                return
            # Make executable
            os.chmod(staged, 0o755)

            replaced = 0
            for vp in vendor_paths:
                if not os.path.isfile(vp):
                    logger.info("codex: vendor path not present, skipping: %s", vp)
                    continue
                try:
                    # Try direct copy first
                    proc = await asyncio.to_thread(
                        subprocess.run,
                        ["cp", "-f", staged, vp],
                        capture_output=True, text=True, timeout=30,
                    )
                    if proc.returncode != 0:
                        # Fall back to sudo
                        proc = await asyncio.to_thread(
                            subprocess.run,
                            ["sudo", "-n", "cp", "-f", staged, vp],
                            capture_output=True, text=True, timeout=30,
                        )
                    if proc.returncode == 0:
                        # Ensure executable
                        await asyncio.to_thread(
                            subprocess.run,
                            ["chmod", "+x", vp],
                            capture_output=True, timeout=10,
                        )
                        logger.info("codex: replaced vendor binary at %s", vp)
                        replaced += 1
                    else:
                        logger.warning(
                            "codex: could not replace %s (rc=%d): %s",
                            vp, proc.returncode, (proc.stderr or "")[:200],
                        )
                except (OSError, subprocess.SubprocessError) as exc:
                    logger.warning("codex: error replacing %s: %s", vp, exc)

            if replaced == 0:
                logger.warning(
                    "codex: no vendor binaries were replaced -- "
                    "has npm install -g @openai/codex run?"
                )
        finally:
            try:
                os.unlink(staged)
            except OSError:
                pass

    async def _write_codex_config(
        self,
        cfg: CodexConfig,
        *,
        otel_endpoint: str | None = None,
    ) -> None:
        """Write the run's Codex config with MCP server + provider routing."""
        sandbox = self.executor.sandbox

        node_exe = sandbox.node
        mcp_entry = self._join(
            sandbox.mcp_server_dir, "src", "index.js",
            is_linux=sandbox.is_linux,
        )
        # TOML basic strings interpret backslash escapes (\\U, \\n, ...), so a
        # raw Windows path like C:\Users\User\node...\node.exe breaks the
        # parser. node + Node's require() accept forward slashes on Windows,
        # so normalise to '/' to keep the TOML valid.
        if not sandbox.is_linux:
            node_exe = node_exe.replace("\\", "/")
            mcp_entry = mcp_entry.replace("\\", "/")

        # Build TOML content.
        # Top-level keys MUST appear before any [table] header in TOML.
        preamble = f'model_reasoning_effort = "{cfg.reasoning_effort}"\n'
        if cfg.web_search is not None:
            preamble += f"web_search = {json.dumps(cfg.web_search)}\n"
        if cfg.context_window is not None:
            preamble += f"model_context_window = {cfg.context_window}\n"
        if cfg.auto_compact_token_limit is not None:
            preamble += f"model_auto_compact_token_limit = {cfg.auto_compact_token_limit}\n"

        # Provider-driven routing (explicit, not model-name heuristic).
        is_openrouter = (cfg.provider == "openrouter")
        if is_openrouter:
            preamble += 'model_provider = "openrouter"\n'
        elif cfg.provider == "custom":
            preamble += f'model_provider = {json.dumps(cfg.model_provider_name)}\n'

        # Model catalog (models not in codex's bundled catalog). Write the shipped catalog
        # content to ~/.codex/model_catalog.json and point config.toml at it via
        # ``model_catalog_json`` (must be an absolute path — codex parses it as
        # AbsolutePathBuf). The content travelled here in the serialized config
        # (cfg.model_catalog_content), already sanitised host-side.
        home = os.path.expanduser("~")
        if cfg.provider == "chatgpt":
            run_name = Path(self.executor.work_dir.replace("\\", "/")).name
            codex_config_dir = os.path.join(home, ".ale", "codex-account", run_name)
        else:
            codex_config_dir = os.path.join(home, ".codex")
        self._codex_home = codex_config_dir
        os.makedirs(codex_config_dir, exist_ok=True)
        if cfg.model_catalog_content:
            catalog_path = os.path.join(codex_config_dir, "model_catalog.json")
            Path(catalog_path).write_text(cfg.model_catalog_content, encoding="utf-8")
            toml_catalog_path = (
                catalog_path.replace("\\", "/") if not sandbox.is_linux
                else catalog_path
            )
            preamble += f'model_catalog_json = "{toml_catalog_path}"\n'
            logger.info("codex: model catalog written to %s", catalog_path)

        config_toml = preamble + "\n"

        # MCP server config for CUA bridge. CUA_SERVER_URL points the bridge at
        # this image's cua-server port (it otherwise defaults to 5000, wrong on
        # ale-kasm which runs on 8000). URL is host:port only — no backslashes,
        # safe in a TOML basic string.
        cua_url = self.executor.cua_bridge_url()
        coordinate_space = cfg.coordinate_space or (
            "normalized" if "gemini" in cfg.model.lower() else "pixel"
        )
        config_toml += (
            "[mcp_servers.cua]\n"
            'type = "stdio"\n'
            f'command = "{node_exe}"\n'
            f'args = ["{mcp_entry}"]\n'
            f'env = {{ CUA_SERVER_URL = "{cua_url}", '
            f'CUA_COORDINATE_SPACE = "{coordinate_space}" }}\n'
        )
        if cfg.require_cua_mcp:
            config_toml += "required = true\nstartup_timeout_sec = 60\n"

        # OpenRouter provider block
        if is_openrouter:
            # base_url override lets the openrouter routing path point at any
            # OpenAI-compatible gateway that speaks the Responses API (this
            # codex build dropped the chat wire), e.g. Volcengine Ark
            # (https://ark.cn-beijing.volces.com/api/v3). Default = OpenRouter.
            or_base = cfg.base_url or "https://openrouter.ai/api/v1"
            config_toml += (
                "\n[model_providers.openrouter]\n"
                'name = "openrouter"\n'
                f'base_url = "{or_base}"\n'
            )
            # Key source: a literal cfg.api_key (travels with the serialized
            # config — typically `api_key: ${env:ARK_API_KEY}` in the agent
            # yaml, so no extra env passthrough is needed) is written as the
            # provider's experimental_bearer_token; otherwise fall back to the
            # OPENROUTER_API_KEY env var.
            if cfg.api_key:
                config_toml += f'experimental_bearer_token = "{cfg.api_key}"\n'
            else:
                config_toml += 'env_key = "OPENROUTER_API_KEY"\n'

        if cfg.provider == "custom":
            settings = dict(cfg.model_provider_config)
            settings.setdefault("name", cfg.model_provider_name)
            settings.setdefault("wire_api", "responses")
            if cfg.api_key:
                # The host-resolved credential travels with the agent config;
                # its original env variable need not exist in the guest VM.
                settings.pop("env_key", None)
                settings["experimental_bearer_token"] = cfg.api_key
            config_toml += f'\n[model_providers.{json.dumps(cfg.model_provider_name)}]\n'
            for key, value in settings.items():
                config_toml += f'{key} = {json.dumps(value, ensure_ascii=False)}\n'

        # Feature overrides → codex [features] map (== tool surface). Each entry
        # force-enables (true) or force-disables (false) a codex feature; an
        # empty map leaves codex's defaults untouched. codex's features table is
        # a single bool map so both directions live here (e.g. enable
        # multi_agent_v2 + disable multi_agent). Keys are validated by codex at
        # load (unknown keys warn); see CodexConfig.feature_overrides and the
        # codex.yaml preset for the documented headless-meaningful keys.
        if cfg.feature_overrides:
            config_toml += "\n[features]\n"
            for key, val in cfg.feature_overrides.items():
                config_toml += f"{key} = {'true' if val else 'false'}\n"
            logger.info(
                "codex: feature overrides -> %s",
                ", ".join(f"{k}={'on' if v else 'off'}"
                          for k, v in cfg.feature_overrides.items()),
            )

        if otel_endpoint is not None:
            config_toml += (
                "\n[otel]\n"
                'environment = "ale"\n'
                "log_user_prompt = true\n"
                'trace_exporter = "none"\n'
                'metrics_exporter = "none"\n'
                "exporter = { otlp-http = { "
                f'endpoint = "{otel_endpoint}", protocol = "json"'
                " } }\n"
            )

        # Write config file (codex_config_dir created above).
        config_path = os.path.join(codex_config_dir, "config.toml")
        Path(config_path).write_text(config_toml, encoding="utf-8")
        logger.info("codex: config written to %s", config_path)

    # =========================================================================
    # launch
    # =========================================================================

    async def launch(self, prompt: str) -> AgentRunResult:
        cfg: CodexConfig = self.config  # type: ignore[assignment]
        wd = Path(self.executor.work_dir)
        wd.mkdir(parents=True, exist_ok=True)

        prompt_file = wd / "prompt.txt"
        transcript_file = wd / "transcript.jsonl"
        stderr_log = wd / "stderr.log"
        pid_file = wd / "codex.pid"
        collector = CodexOtelCollector(wd) if cfg.otel_enabled else None

        for f in (transcript_file, stderr_log, pid_file):
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass

        prompt_file.write_text(prompt, encoding="utf-8")

        # Codex requires being in a git repo
        git_dir = wd / ".git"
        if not git_dir.exists():
            await asyncio.to_thread(
                subprocess.run,
                ["git", "init"],
                capture_output=True, cwd=str(wd), timeout=15,
            )

        windows_job: int | None = None
        proc: subprocess.Popen | None = None
        t0 = time.monotonic()

        try:
            if cfg.provider == "chatgpt":
                self._write_chatgpt_auth()
            env = self._build_env(cfg)
            if collector is not None:
                collector.start()
                await self._write_codex_config(cfg, otel_endpoint=collector.endpoint)
                logger.info("codex: OTel collector listening at %s", collector.endpoint)

            resume_prompt_file = wd / "rate_limit_resume_prompt.txt"
            resume_attempt = 0
            thread_id: str | None = None
            while True:
                is_resume = resume_attempt > 0
                argv = (
                    self._build_resume_argv(cfg, thread_id)
                    if is_resume and thread_id
                    else self._build_argv(cfg)
                )
                input_file = resume_prompt_file if is_resume else prompt_file
                output_mode = "ab" if is_resume else "wb"
                transcript_offset = (
                    transcript_file.stat().st_size if transcript_file.exists() else 0
                )
                stderr_offset = stderr_log.stat().st_size if stderr_log.exists() else 0

                with (
                    open(input_file, "rb") as pin,  # noqa: ASYNC230
                    open(transcript_file, output_mode) as tout,  # noqa: ASYNC230
                    open(stderr_log, output_mode) as terr,  # noqa: ASYNC230
                ):
                    proc = await asyncio.to_thread(
                        subprocess.Popen,
                        argv,
                        stdin=pin,
                        stdout=tout,
                        stderr=terr,
                        env=env,
                        cwd=str(wd),
                        start_new_session=hasattr(os, "setsid"),
                    )
                windows_job = self._assign_windows_kill_job(proc)
                pid_file.write_text(str(proc.pid), encoding="ascii")
                logger.info(
                    "codex: spawned pid=%s%s",
                    proc.pid,
                    f" (rate-limit resume {resume_attempt})" if is_resume else "",
                )

                try:
                    while proc.poll() is None:
                        await asyncio.sleep(_POLL_INTERVAL_S)
                except asyncio.CancelledError:
                    self._terminate_proc_group(proc, force=False)
                    try:
                        await asyncio.wait_for(
                            asyncio.to_thread(proc.wait), timeout=_TERM_GRACE_S,
                        )
                    except (TimeoutError, asyncio.CancelledError):
                        self._terminate_proc_group(proc, force=True)
                    raise
                finally:
                    self._close_windows_job(windows_job)
                    windows_job = None

                if proc.returncode == 0 or resume_attempt >= cfg.rate_limit_resume_retries:
                    break
                if not (
                    self._has_rate_limit_error(transcript_file, transcript_offset)
                    or self._has_rate_limit_error(stderr_log, stderr_offset)
                ):
                    break
                thread_id = thread_id or self._read_thread_id(transcript_file)
                if not thread_id:
                    logger.warning(
                        "codex: cannot resume after 429 because thread.started is missing"
                    )
                    break

                delay_s = min(
                    cfg.rate_limit_backoff_base_s * (2**resume_attempt),
                    cfg.rate_limit_backoff_max_s,
                )
                resume_attempt += 1
                resume_prompt_file.write_text(
                    "The previous turn was interrupted by a transient HTTP 429. "
                    "Continue the original task from the current workspace state. "
                    "Do not restart completed work.\n",
                    encoding="utf-8",
                )
                logger.warning(
                    "codex: HTTP 429 after internal retries; resuming thread %s "
                    "in %.1fs (attempt %d/%d)",
                    thread_id,
                    delay_s,
                    resume_attempt,
                    cfg.rate_limit_resume_retries,
                )
                await asyncio.sleep(delay_s)
        finally:
            # On Windows, closing a kill-on-close Job Object terminates any
            # shell/KiCad children that survived Codex or a shell timeout.
            # Do this before telemetry finalization so leaked GUI/tool
            # processes cannot starve the collector's final allocations.
            self._close_windows_job(windows_job)
            try:
                if collector is not None:
                    collector.stop()
            finally:
                # Codex keeps the Responses reasoning items in its own session
                # JSONL (including encrypted_content).  The --json stdout
                # stream intentionally omits those opaque items, so snapshot
                # the matching session before the VM is torn down.  This is
                # best-effort and never changes the agent result.
                if getattr(cfg, "capture_session", True):
                    try:
                        self._capture_codex_session(wd, transcript_file)
                    except (OSError, ValueError, TypeError) as exc:
                        logger.warning("codex: session capture failed: %s", exc)
                if cfg.provider == "chatgpt":
                    self._remove_chatgpt_auth()

        if proc is None:
            raise RuntimeError("codex: process did not start")
        duration_s = time.monotonic() - t0
        exit_code = proc.returncode
        status = "completed" if exit_code == 0 else "failed"
        error: str | None = None
        if status == "failed":
            error = _diagnose_failure(stderr_log, transcript_file, exit_code)
        return AgentRunResult(
            status=status,
            pid=proc.pid,
            exit_code=exit_code,
            transcript_path=str(transcript_file),
            stderr_path=str(stderr_log),
            duration_s=duration_s,
            error=error,
        )

    @staticmethod
    def _terminate_proc_group(proc: subprocess.Popen, *, force: bool) -> None:
        """Signal codex and everything it spawned (sub-agents, stdio MCP servers).

        launch() sets ``start_new_session=True`` on POSIX, so the child leads its
        own process group; signalling the whole group (``killpg``) reaps codex's
        children instead of orphaning them. Windows has no setsid, so we fall
        back to terminating the single child. ``force`` picks SIGKILL vs SIGTERM
        (POSIX) / ``kill`` vs ``terminate`` (Windows).
        """
        try:
            if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                import signal  # POSIX-only constants; safe under killpg guard
                os.killpg(
                    os.getpgid(proc.pid),
                    signal.SIGKILL if force else signal.SIGTERM,
                )
            elif force:
                proc.kill()
            else:
                proc.terminate()
        except (ProcessLookupError, OSError):
            pass

    @staticmethod
    def _assign_windows_kill_job(proc: subprocess.Popen) -> int | None:
        """Assign Codex to a Windows Job Object that kills surviving children.

        Native Codex shell timeouts can end the outer PowerShell while leaving
        heavyweight descendants such as KiCad's embedded Python alive.  Job
        membership is inherited by descendants, including processes that later
        become orphaned, so closing this handle at rollout teardown reliably
        reaps the entire harness tree.  Failure is non-fatal for compatibility
        with Windows hosts whose parent job forbids nested jobs.
        """
        if os.name != "nt":
            return None

        import ctypes
        from ctypes import wintypes

        class IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class ExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimitInformation),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            logger.warning(
                "codex: CreateJobObjectW failed: winerror=%s", ctypes.get_last_error(),
            )
            return None

        info = ExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            handle, 9, ctypes.byref(info), ctypes.sizeof(info),
        ):
            error = ctypes.get_last_error()
            kernel32.CloseHandle(handle)
            logger.warning(
                "codex: SetInformationJobObject failed: winerror=%s", error,
            )
            return None

        process_handle = wintypes.HANDLE(int(proc._handle))  # type: ignore[attr-defined]
        if not kernel32.AssignProcessToJobObject(handle, process_handle):
            error = ctypes.get_last_error()
            kernel32.CloseHandle(handle)
            logger.warning(
                "codex: AssignProcessToJobObject failed for pid=%s: winerror=%s",
                proc.pid,
                error,
            )
            return None
        logger.info("codex: Windows kill-on-close job assigned to pid=%s", proc.pid)
        return int(handle)

    @staticmethod
    def _close_windows_job(handle: int | None) -> None:
        if handle is None or os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            if not kernel32.CloseHandle(wintypes.HANDLE(handle)):
                logger.warning(
                    "codex: CloseHandle(job) failed: winerror=%s",
                    ctypes.get_last_error(),
                )
        except (AttributeError, OSError, ValueError) as exc:
            logger.warning("codex: failed to close Windows job: %s", exc)

    # =========================================================================
    # internals
    # =========================================================================

    @staticmethod
    def _join(*parts: str, is_linux: bool) -> str:
        sep = "/" if is_linux else "\\"
        head = parts[0].rstrip("/\\")
        tail = sep.join(p.strip("/\\") for p in parts[1:])
        return f"{head}{sep}{tail}" if tail else head

    def _build_argv(self, cfg: CodexConfig) -> list[str]:
        """Build the codex exec command line.

        ``codex exec`` reads the prompt from stdin when no positional
        prompt is given; the caller wires the prompt file to the child's
        stdin. Building a plain argv (no shell) works identically on
        Linux and Windows (the win npm shim is ``codex.cmd``, which
        ``subprocess`` launches directly).
        """
        argv = [self._codex_path, "exec", "--model", cfg.model, "--json"]
        if cfg.yolo:
            argv += ["--dangerously-bypass-approvals-and-sandbox"]
        else:
            argv += ["--full-auto", "--sandbox", cfg.sandbox_mode]
        return argv

    def _build_resume_argv(self, cfg: CodexConfig, thread_id: str) -> list[str]:
        """Build a non-interactive command that continues an existing session."""
        argv = [
            self._codex_path,
            "exec",
            "resume",
            "--model",
            cfg.model,
            "--json",
        ]
        if cfg.yolo:
            argv.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            argv += [
                "-c",
                'approval_policy="never"',
                "-c",
                f'sandbox_mode="{cfg.sandbox_mode}"',
            ]
        argv += [thread_id, "-"]
        return argv

    @staticmethod
    def _read_thread_id(transcript_file: Path) -> str | None:
        if not transcript_file.exists():
            return None
        with transcript_file.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") != "thread.started":
                    continue
                thread_id = event.get("thread_id") or event.get("session_id")
                if thread_id:
                    return str(thread_id)
        return None

    @staticmethod
    def _has_rate_limit_error(path: Path, start_offset: int) -> bool:
        if not path.exists():
            return False
        end_offset = path.stat().st_size
        with path.open("rb") as stream:
            stream.seek(max(start_offset, end_offset - 256 * 1024))
            tail = stream.read().lower()
        return any(
            marker in tail
            for marker in (
                b"last status: 429",
                b"429 too many requests",
                b"http 429",
                b"status_code=429",
                b'"http_status":429',
                b"too many requests",
                b"rate limit",
                b"rate_limited",
                b"ratelimit",
            )
        )

    def _write_chatgpt_auth(self) -> None:
        auth_content = (self.executor.env or {}).get("CODEX_AUTH_JSON", "").strip()
        if not auth_content:
            auth_content = os.environ.get("CODEX_AUTH_JSON", "").strip()
        if not auth_content:
            raise RuntimeError(
                "codex: provider=chatgpt but CODEX_AUTH_JSON is not set"
            )
        try:
            payload = json.loads(auth_content)
        except json.JSONDecodeError as exc:
            raise RuntimeError("codex: CODEX_AUTH_JSON is invalid JSON") from exc
        if not isinstance(payload, dict) or not payload:
            raise RuntimeError("codex: CODEX_AUTH_JSON is empty or invalid")

        codex_home_raw = str(getattr(self, "_codex_home", "")).strip()
        if not codex_home_raw:
            raise RuntimeError("codex: isolated CODEX_HOME was not initialized")
        codex_home = Path(codex_home_raw)
        codex_home.mkdir(parents=True, exist_ok=True)
        auth_path = codex_home / "auth.json"
        auth_path.write_text(auth_content, encoding="utf-8")
        try:
            auth_path.chmod(0o600)
        except OSError:
            pass
        self._chatgpt_auth_path = auth_path
        logger.info("codex: transient ChatGPT auth written to isolated CODEX_HOME")

    def _remove_chatgpt_auth(self) -> None:
        auth_path = getattr(self, "_chatgpt_auth_path", None)
        self._chatgpt_auth_path = None
        if auth_path is None:
            return
        try:
            Path(auth_path).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("codex: failed to remove transient ChatGPT auth: %s", exc)

    def _build_env(self, cfg: CodexConfig) -> dict[str, str]:
        env = os.environ.copy()
        for k, v in (self.executor.env or {}).items():
            env[k] = v

        # Provider-driven routing (explicit, not model-name heuristic).
        if cfg.provider in {"openrouter", "custom"}:
            # OpenRouter: needs OPENROUTER_API_KEY, clear OPENAI_API_KEY
            # to avoid confusion. When a literal cfg.api_key is supplied (e.g.
            # for an Ark base_url override) the key travels in config.toml as
            # experimental_bearer_token, so OPENROUTER_API_KEY is not required.
            key_env = (
                cfg.model_provider_config.get("env_key", "")
                if cfg.provider == "custom" else "OPENROUTER_API_KEY"
            )
            or_key = env.get(key_env, "")
            if not or_key and not cfg.api_key:
                raise RuntimeError(
                    f"codex: provider={cfg.provider} requires api_key or its configured env_key"
                )
            # Remove direct OpenAI keys to avoid routing confusion
            for variable in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
                if variable != key_env:
                    env.pop(variable, None)
        elif cfg.provider == "direct":
            # Direct OpenAI routing
            oai_key = env.get("OPENAI_API_KEY", "")
            if not oai_key:
                raise RuntimeError(
                    "codex: provider=direct but OPENAI_API_KEY is not set. "
                    "Export it or pass it via executor env before launch()."
                )
            env["CODEX_API_KEY"] = oai_key
        elif cfg.provider == "chatgpt":
            if not env.get("CODEX_AUTH_JSON", "").strip():
                raise RuntimeError(
                    "codex: provider=chatgpt but CODEX_AUTH_JSON is not set"
                )
            codex_home = str(getattr(self, "_codex_home", "")).strip()
            if not codex_home:
                raise RuntimeError("codex: isolated CODEX_HOME was not initialized")
            env["CODEX_HOME"] = codex_home
            env.pop("OPENAI_API_KEY", None)
            env.pop("OPENROUTER_API_KEY", None)
            env.pop("CODEX_API_KEY", None)
            env.pop("OPENAI_BASE_URL", None)
            env.pop("CODEX_AUTH_JSON", None)
        else:
            raise RuntimeError(
                f"codex: unknown provider {cfg.provider!r} "
                "(expected 'openrouter', 'custom', 'direct', or 'chatgpt')"
            )

        if cfg.proxy_url:
            env["HTTP_PROXY"] = cfg.proxy_url
            env["HTTPS_PROXY"] = cfg.proxy_url
            env["ALL_PROXY"] = cfg.proxy_url
            no_proxy = env.get("NO_PROXY", env.get("no_proxy", ""))
            entries = [item.strip() for item in no_proxy.split(",") if item.strip()]
            for local_host in ("127.0.0.1", "localhost", "::1"):
                if local_host not in entries:
                    entries.append(local_host)
            env["NO_PROXY"] = ",".join(entries)

        env["NO_COLOR"] = "1"
        return env

    # =========================================================================
    # parse_artifacts
    # =========================================================================

    def _capture_codex_session(self, work_dir: Path, transcript_file: Path) -> None:
        """Copy this run's Codex session JSONL into ``work_dir``.

        Codex session filenames contain the ``thread.started`` ID.  Matching
        by ID avoids copying sessions from an earlier run when the VM/template
        reuses ``~/.codex``.  A small manifest is written even when no matching
        file exists, so the host artifact is explicit about capture status.
        """
        codex_home_raw = str(getattr(self, "_codex_home", "")).strip()
        # Never interpret an unset home as a relative ``./sessions`` path in
        # the task work directory; that could accidentally capture unrelated
        # task data.
        session_root = Path(codex_home_raw) / "sessions" if codex_home_raw else None
        capture_dir = work_dir / self._SESSION_ARTIFACT_DIR
        capture_dir.mkdir(parents=True, exist_ok=True)

        thread_id = self._read_thread_id(transcript_file)

        matches: list[Path] = []
        if thread_id and session_root is not None and session_root.is_dir():
            for candidate in sorted(session_root.rglob("*.jsonl")):
                if not candidate.is_file():
                    continue
                if thread_id in candidate.name:
                    matches.append(candidate)
                    continue
                # Some Codex builds omit the thread ID from the filename but
                # put it in the session_meta record. Inspect only the first
                # small prefix so a large transcript is never read twice.
                try:
                    prefix = candidate.read_bytes()[:64 * 1024]
                except OSError:
                    continue
                if thread_id.encode("utf-8") in prefix:
                    matches.append(candidate)

        copied: list[str] = []
        for source in matches:
            # Keep the date directory layout while preventing path traversal
            # and collisions between multiple matching session files.
            assert session_root is not None
            relative = source.relative_to(session_root)
            destination = capture_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied.append(str(relative).replace("\\", "/"))

        manifest = {
            "status": "captured" if copied else "not_found",
            "thread_id": thread_id,
            "session_root": str(session_root) if session_root is not None else None,
            "files": copied,
        }
        (capture_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if copied:
            logger.info("codex: captured session %s", ", ".join(copied))
        else:
            logger.info("codex: no session JSONL found for thread %s", thread_id)

    @classmethod
    def parse_artifacts(
        cls,
        *,
        work_dir: Path,
        config: CodexConfig,
        run_result: AgentRunResult,
        builder: TrajectoryBuilder,
    ) -> None:
        """Parse Codex NDJSON transcript into trajectory steps.

        Codex ``--json`` outputs NDJSON with event types:
        - ``item.started``: initial item data (tool call args, command)
        - ``item.completed``: final item data (results, output)
        - ``turn.completed``: usage stats
        - ``thread.started``, ``error``, etc.
        """
        try:
            recover_telemetry_artifacts(work_dir)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("codex: could not recover telemetry artifacts: %s", exc)

        transcript_file = work_dir / "transcript.jsonl"
        if not transcript_file.exists():
            builder.add_step(
                source="system",
                message=f"codex: no transcript at {transcript_file}",
                extra={"reason": "no_transcript"},
            )
            return

        raw = transcript_file.read_text(encoding="utf-8", errors="replace")
        # Strip UTF-8 BOM if present (PowerShell on Windows may produce this)
        raw = raw.removeprefix("﻿")

        events: list[dict] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                events.append({"raw": line, "parse_error": True})

        # Track started items for merging with completed
        started_items: dict[str, dict] = {}
        completed_ids: set[str] = set()

        for event in events:
            etype = event.get("type", "")

            if etype == "item.started":
                item = event.get("item", {})
                item_id = item.get("id", "")
                if item_id:
                    started_items[item_id] = item
                continue

            if etype == "item.completed":
                cls._consume_item_completed(event, started_items, completed_ids, builder)
                continue

            if etype == "turn.completed":
                cls._consume_turn_completed(event, builder)
                continue

            if etype == "error":
                builder.add_step(
                    source="system",
                    message=event.get("message", str(event.get("error", ""))),
                )

        # Emit steps for items that started but never completed (timeout/kill)
        for item_id, item in started_items.items():
            if item_id in completed_ids:
                continue
            item_type = item.get("type", "")
            if item_type == "mcp_tool_call":
                builder.add_step(
                    source="agent",
                    tool_calls=[ToolCall(
                        id=item_id,
                        name=item.get("tool", ""),
                        arguments=item.get("arguments", {}),
                    )],
                    extra={"server": item.get("server", ""), "status": "incomplete"},
                )

        builder.trajectory.extra.setdefault("codex", {}).update({
            "exit_code": run_result.exit_code,
            "transcript_path": str(transcript_file),
            "telemetry_path": str(work_dir / "telemetry.jsonl"),
            "telemetry_summary_path": str(work_dir / "telemetry_summary.json"),
        })

    @classmethod
    def _consume_item_completed(
        cls,
        event: dict,
        started_items: dict[str, dict],
        completed_ids: set[str],
        builder: TrajectoryBuilder,
    ) -> None:
        """Process an ``item.completed`` NDJSON event."""
        item = event.get("item", {})
        item_type = item.get("type", "")
        item_id = item.get("id", "")
        completed_ids.add(item_id)
        started = started_items.get(item_id, {})

        if item_type == "agent_message":
            builder.add_step(
                source="agent",
                message=item.get("text", ""),
                extra={"item_id": item_id},
            )

        elif item_type == "reasoning":
            builder.add_step(
                source="agent",
                reasoning=item.get("text", ""),
                extra={"item_id": item_id},
            )

        elif item_type == "command_execution":
            cmd = item.get("command", "") or started.get("command", "")
            output = item.get("aggregated_output", "") or started.get(
                "aggregated_output", ""
            )
            builder.add_step(
                source="agent",
                tool_calls=[ToolCall(
                    id=item_id,
                    name="shell",
                    arguments={"command": cmd},
                )],
            )
            builder.add_step(
                source="environment",
                observation=Observation(results=[
                    ToolResult(
                        tool_call_id=item_id,
                        content=[ContentPart(type="text", text=output)],
                        is_error=(item.get("exit_code") or 0) != 0,
                    ),
                ]),
                extra={
                    "exit_code": item.get("exit_code"),
                    "status": item.get("status", ""),
                },
            )

        elif item_type == "mcp_tool_call":
            builder.add_step(
                source="agent",
                tool_calls=[ToolCall(
                    id=item_id,
                    name=item.get("tool", ""),
                    arguments=item.get("arguments", {}),
                )],
                extra={
                    "server": item.get("server", ""),
                    "status": item.get("status", ""),
                },
            )
            # Extract tool result
            result_data = item.get("result")
            error_data = item.get("error")
            result_text = ""
            image_parts: list[ContentPart] = []
            if error_data:
                result_text = str(error_data)
            elif result_data:
                if isinstance(result_data, dict):
                    content_blocks = result_data.get("content", [])
                    text_chunks: list[str] = []
                    for block in (
                        content_blocks if isinstance(content_blocks, list) else []
                    ):
                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                text_chunks.append(block.get("text", ""))
                            elif block.get("type") == "image" and block.get("data"):
                                # MCP/CUA screenshot block (flat shape):
                                # {"type":"image","data":"<base64>","mimeType":...}.
                                # Keep it so persist_screenshots() can extract it
                                # instead of collapsing to "[image]".
                                image_parts.append(ContentPart(
                                    type="image",
                                    image=ImageSource(
                                        type="base64",
                                        media_type=block.get("mimeType", "image/png"),
                                        data=block.get("data"),
                                    ),
                                ))
                    if text_chunks:
                        result_text = "\n".join(text_chunks)
                    elif not image_parts:
                        result_text = json.dumps(result_data)[:500]
                else:
                    result_text = str(result_data)[:500]
            if result_text or image_parts or item.get("status") == "completed":
                tr_content: list[ContentPart] = []
                if result_text:
                    tr_content.append(ContentPart(type="text", text=result_text))
                tr_content.extend(image_parts)
                builder.add_step(
                    source="environment",
                    observation=Observation(results=[
                        ToolResult(
                            tool_call_id=item_id,
                            content=tr_content,
                            is_error=bool(error_data),
                        ),
                    ]),
                )

        elif item_type == "file_change":
            builder.add_step(
                source="environment",
                message="[file_change]",
                extra={
                    "item_id": item_id,
                    "changes": item.get("changes", []),
                    "status": item.get("status", ""),
                },
            )

        elif item_type == "web_search":
            builder.add_step(
                source="agent",
                tool_calls=[ToolCall(
                    id=item_id,
                    name="web_search",
                    arguments={"query": item.get("query", "")},
                )],
                extra={"item_id": item_id},
            )

        elif item_type == "error":
            builder.add_step(
                source="system",
                message=item.get("message", ""),
                extra={"item_id": item_id},
            )

    @classmethod
    def _consume_turn_completed(
        cls,
        event: dict,
        builder: TrajectoryBuilder,
    ) -> None:
        """Extract usage from a ``turn.completed`` event and attach
        as metrics on a synthetic step."""
        usage = event.get("usage")
        if not usage:
            return

        input_tokens = usage.get("input_tokens", 0) or 0
        output_tokens = usage.get("output_tokens", 0) or 0
        cached = usage.get("cached_input_tokens")
        if cached is None:
            details = usage.get("input_tokens_details") or {}
            if isinstance(details, dict):
                cached = details.get("cached_tokens")
        cached = cached or 0

        metrics = StepMetrics(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cached if cached > 0 else None,
        )
        # Attach metrics to the most recent agent step if available,
        # otherwise emit a synthetic completion step.
        steps = builder.trajectory.steps
        if steps and steps[-1].source == "agent" and steps[-1].metrics is None:
            steps[-1].metrics = metrics
        else:
            builder.add_step(
                source="agent",
                message="[turn.completed]",
                metrics=metrics,
                extra={"codex_turn_usage": usage},
            )


def _diagnose_failure(stderr_log: Path, transcript: Path, exit_code: int | None) -> str:
    parts = [f"agent failed (rc={exit_code})"]
    stderr_text = _read_text_tolerant(stderr_log)
    tx_text = _read_text_tolerant(transcript)
    if stderr_text.strip():
        parts.append(f"stderr tail: ...{stderr_text[-800:]}")
    if tx_text.strip():
        parts.append(f"transcript tail: ...{tx_text[-800:]}")
    return " | ".join(parts)


def _read_text_tolerant(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, OSError):
        return ""
