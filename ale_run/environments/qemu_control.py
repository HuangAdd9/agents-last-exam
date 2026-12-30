"""CUA-independent QEMU probes and token-scoped shared control files."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_LIMIT = 128 * 1024

_WINDOWS_DESKTOP_PROBE = r"""
$ErrorActionPreference = 'Stop'
$now = [DateTime]::UtcNow
$start = $now.AddHours(-1)
$events = @()
$eventStatus = 'ok'
$eventError = $null
try {
    $events = @(Get-WinEvent -FilterHashtable @{
        LogName = 'Security'; Id = 4778,4779,4800,4801,4802,4803; StartTime = $start
    } -MaxEvents 64 | ForEach-Object {
        $event = $_
        $xml = [xml]($event.ToXml())
        $fields = @{}
        foreach ($field in $xml.Event.EventData.Data) {
            $fields[$field.Name] = $field.InnerText
        }
        $logon = $fields['TargetLogonId']
        if (-not $logon) { $logon = $fields['LogonID'] }
        [ordered]@{
            id = $event.Id
            time_utc = $event.TimeCreated.ToUniversalTime().ToString('o')
            record_id = $event.RecordId
            session_id = $fields['SessionId']
            session_name = $fields['SessionName']
            logon_id = $logon
        }
    })
} catch {
    if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') {
        $eventStatus = 'unavailable'
        $eventError = $_.Exception.Message
    }
}
$ErrorActionPreference = 'Continue'
$sessions = @(query.exe session 2>&1 | ForEach-Object { $_.ToString() })
$sessionExit = $LASTEXITCODE
$audit = @(auditpol.exe /get '/subcategory:{0CCE921C-69AE-11D9-BED3-505054503030}' /r 2>&1 |
    ForEach-Object { $_.ToString() })
$auditExit = $LASTEXITCODE
$machine = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System'
$user = 'HKCU:\Control Panel\Desktop'
$policy = 'HKCU:\Software\Policies\Microsoft\Windows\Control Panel\Desktop'
$screenSaverKeys = 'ScreenSaveActive', 'ScreenSaveTimeOut', 'ScreenSaverIsSecure'
[ordered]@{
    time_utc = $now.ToString('o')
    probe_session_id = (Get-Process -Id $PID).SessionId
    sessions = @{ exit_code = $sessionExit; lines = $sessions }
    audit_policy = @{ exit_code = $auditExit; lines = $audit }
    policy = @{
        machine_inactivity_s = (Get-ItemProperty $machine -ErrorAction SilentlyContinue).InactivityTimeoutSecs
        probe_user = (Get-ItemProperty $user -ErrorAction SilentlyContinue | Select-Object $screenSaverKeys)
        probe_user_policy = (Get-ItemProperty $policy -ErrorAction SilentlyContinue | Select-Object $screenSaverKeys)
    }
    security_log = @{
        status = $eventStatus; error = $eventError; start_utc = $start.ToString('o')
        max_events = 64; events = $events
    }
} | ConvertTo-Json -Depth 5 -Compress
"""


async def docker_query(*args: str, timeout: float = 5) -> dict[str, Any]:
    """Run a bounded Docker query, killing its client on timeout/cancellation."""
    proc = await asyncio.create_subprocess_exec(
        "docker",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    async def read(stream):
        data = bytearray()
        while len(data) <= _LIMIT:
            chunk = await stream.read(min(16384, _LIMIT + 1 - len(data)))
            if not chunk:
                return data.decode(errors="replace")
            data.extend(chunk)
        raise ValueError("Docker query output exceeded limit")

    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await asyncio.gather(read(proc.stdout), read(proc.stderr))
            await proc.wait()
            return {"returncode": proc.returncode, "stdout": stdout, "stderr": stderr}
    finally:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()


async def query_qmp(
    container: str, *, timeout: float = 5, screenshot: bool = False,
) -> dict[str, Any]:
    """Inspect QEMU or save the display seen by noVNC without guest interaction."""
    proc = await asyncio.create_subprocess_exec(
        "docker",
        "exec",
        "-i",
        container,
        "nc",
        "-w",
        "4",
        "127.0.0.1",
        "7200",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=65536,
    )
    try:
        async with asyncio.timeout(timeout):
            greeting = json.loads(await proc.stdout.readline())
            if not isinstance(greeting, dict) or "QMP" not in greeting:
                raise ValueError("missing QMP greeting")
            result = {}
            commands = ("screendump",) if screenshot else ("query-status", "query-kvm")
            for command in ("qmp_capabilities", *commands):
                request: dict[str, Any] = {"execute": command, "id": command}
                if command == "screendump":
                    request["arguments"] = {"filename": "/storage/ale-startup.png", "format": "png"}
                proc.stdin.write((json.dumps(request) + "\n").encode())
                await proc.stdin.drain()
                for _ in range(64):
                    response = json.loads(await proc.stdout.readline())
                    if response.get("id") != command:
                        continue
                    if "error" in response:
                        raise RuntimeError(f"QMP {command}: {response['error']}")
                    result[command] = response["return"]
                    break
                else:
                    raise ValueError("too many unmatched QMP messages")
            if screenshot:
                return {"captured_at": time.time()}
            return {"status": result["query-status"], "kvm": result["query-kvm"]}
    finally:
        proc.stdin.close()
        if proc.returncode is None:
            proc.kill()
        await proc.wait()


async def capture_boot_screen(container: str, delay: float) -> dict[str, Any]:
    """Keep the image in the disposable slot until a readiness timeout is confirmed."""
    await asyncio.sleep(delay)
    return await query_qmp(container, screenshot=True)


def _host_pressure() -> dict[str, str]:
    """Linux pressure averages cover the last 10, 60 and 300 seconds."""
    pressure = {}
    for resource in ("cpu", "memory", "io"):
        try:
            pressure[resource] = Path("/proc/pressure", resource).read_text().strip()
        except OSError:
            continue
    return pressure


async def save_boot_timeout(
    container: str,
    storage: Path,
    destination: Path,
    startup: dict[str, Any],
    probes: list[dict[str, Any]],
    capture: asyncio.Task[dict[str, Any]],
) -> None:
    """Preserve the startup evidence before the provider removes its slot."""
    destination.mkdir(parents=True, exist_ok=True)
    try:
        screen = await asyncio.wait_for(capture, timeout=6)
    except Exception as exc:  # noqa: BLE001 - capture must never suppress the probe log
        screen = {"error": f"{type(exc).__name__}: {exc}"}
    startup["screen"] = screen
    startup["probe_history"] = probes
    startup["load_average"] = os.getloadavg()
    startup["host_pressure"] = _host_pressure()
    if "error" not in screen:
        try:
            source = storage / "ale-startup.png"
            if source.is_symlink() or not source.is_file() or source.stat().st_size > 16 * 1024**2:
                raise ValueError("missing or oversized QEMU screenshot")
            data = source.read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("invalid QEMU screenshot")
            (destination / "novnc.png").write_bytes(data)
            screen["file"] = "novnc.png"
        except (OSError, ValueError) as exc:
            screen["error"] = str(exc)
    path = destination / "startup.json"
    path.write_text(json.dumps(startup, indent=2) + "\n")
    sandbox = SimpleNamespace(id=container, metadata={"health_probe_history": probes})
    results = await asyncio.gather(
        collect_diagnostics(sandbox, destination),
        docker_query("stats", "--no-stream", "--format", "{{json .}}", container),
        docker_query(
            "exec", container, "curl", "--noproxy", "*", "-sS", "--max-time", "3",
            "-o", "/dev/null", "-w", "%{http_code}", f"http://172.30.0.2:{startup['guest_port']}/status",
        ),
        return_exceptions=True,
    )
    for key, value in zip(("qemu", "container_stats", "guest_status_from_runner"), results):
        startup[key] = {"error": str(value)} if isinstance(value, BaseException) else value
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(startup, indent=2) + "\n")
    temp.replace(path)


async def inspect_health(sandbox) -> dict[str, Any]:
    """Report hypervisor state separately from unknown guest/solver health."""
    report: dict[str, Any] = {"guest": "unknown", "observed_at": time.time()}
    name = sandbox.metadata.get("container_name") or sandbox.id

    async def inspect():
        # Do not collect Config.Env, mount contents, or arbitrary inspect fields.
        raw = await docker_query("inspect", "--format", "{{json .State}}", name)
        if raw["returncode"]:
            return {"error": raw["stderr"][:1000]}
        state = json.loads(raw["stdout"])
        return {
            key: state.get(key)
            for key in (
                "Status",
                "Running",
                "Paused",
                "OOMKilled",
                "Dead",
                "Pid",
                "ExitCode",
                "StartedAt",
                "FinishedAt",
            )
        }

    values = await asyncio.gather(inspect(), query_qmp(name), return_exceptions=True)
    for key, value in zip(("container", "qmp"), values):
        report[key] = (
            {"error": f"{type(value).__name__}: {value}"}
            if isinstance(value, BaseException)
            else value
        )
    return report


def read_control(directory: Path, name: str, token: str) -> dict | None:
    """Read a size-bounded, token-matched control record from the host share."""
    try:
        with (directory / name).open("rb") as stream:
            raw = stream.read(_LIMIT + 1)
        if len(raw) > _LIMIT:
            return None
        record = json.loads(raw)
        if isinstance(record, dict) and record.get("run_token") == token:
            return record
    except (OSError, ValueError):
        pass
    return None


@dataclass
class HeartbeatWatch:
    """Freshness uses host monotonic observation of sequence advances, not guest time."""

    sequence: int | None = None
    advanced_at: float | None = None
    sampled_at: float | None = None

    def fresh(self, report: dict | None, *, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if not report or not isinstance(report.get("state"), str):
            return False
        if report["state"] not in {"starting", "running", "draining"}:
            return False
        sequence = report.get("sequence")
        if type(sequence) is not int or sequence < 0:
            return False
        if self.sequence is not None and sequence < self.sequence:
            return False
        gap = now - self.sampled_at if self.sampled_at is not None else None
        if gap is None or gap > 45:
            self.advanced_at = None
        elif self.sequence is not None and sequence > self.sequence:
            self.advanced_at = now
        self.sequence = sequence
        self.sampled_at = now
        return self.advanced_at is not None and now - self.advanced_at <= 45

    async def check(self, directory: Path, token: str) -> bool:
        report = read_control(directory, "heartbeat.json", token)
        if self.fresh(report):
            return True
        if report is None:
            return False
        await asyncio.sleep(6)
        return self.fresh(read_control(directory, "heartbeat.json", token))


async def prepare_control(sandbox, token: str) -> tuple[Path, str] | None:
    """Mount a per-run control directory before launch and verify bidirectional I/O."""
    metadata = sandbox.metadata or {}
    if metadata.get("provider") != "qemu":
        return None
    if not re.fullmatch(r"[a-z0-9-]+", token):
        raise ValueError("invalid control token")
    host = Path(metadata["exchange_host_dir"]) / "control" / token
    host.mkdir(parents=True, exist_ok=False)
    (host / "host-probe").write_text(token)
    if sandbox.is_linux:
        mount = f"/tmp/ale-control-{token}"
        guest = f"{mount}/control/{token}"
        command = (
            f"set -eu; mkdir -p {shlex.quote(mount)}; "
            f"sudo -n mount -t cifs {shlex.quote(metadata['exchange_guest_share'])} "
            f"{shlex.quote(mount)} -o guest,vers=3.0,cache=none,actimeo=0,soft,"
            "uid=$(id -u),gid=$(id -g),file_mode=0600,dir_mode=0700; "
            f'test "$(cat {shlex.quote(guest + "/host-probe")})" = {shlex.quote(token)}; '
            f"printf %s {shlex.quote(token)} > {shlex.quote(guest + '/guest-probe')}"
        )
    else:
        guest = metadata["exchange_guest_share"].rstrip("\\") + f"\\control\\{token}"
        command = (
            'powershell -NoProfile -Command "'
            f"if ((Get-Content -Raw -LiteralPath '{guest}\\host-probe') -ne '{token}') "
            "{ exit 1 }; "
            f"[IO.File]::WriteAllText('{guest}\\guest-probe','{token}')\""
        )
    async with asyncio.timeout(45):
        result = await sandbox.run_command(command, timeout=30)
    if result.returncode != 0 or (host / "guest-probe").read_text() != token:
        raise RuntimeError("QEMU independent shared-control handshake failed")
    metadata["control_host_dir"] = str(host)
    return host, guest


async def collect_diagnostics(sandbox, destination: Path) -> dict[str, Any]:
    """Persist bounded independent evidence before VM deletion, including missing probes."""
    destination.mkdir(parents=True, exist_ok=True)
    if getattr(sandbox, "os", None) == "windows":
        report, desktop = await asyncio.gather(
            inspect_health(sandbox), _inspect_windows_desktop(sandbox),
        )
        desktop_path = destination / "windows-desktop.json"
        temp = desktop_path.with_suffix(".tmp")
        temp.write_text(json.dumps(desktop, indent=2) + "\n")
        temp.replace(desktop_path)
        report["windows_desktop"] = {"file": desktop_path.name, "status": desktop["status"]}
    else:
        report = await inspect_health(sandbox)
    name = sandbox.metadata.get("container_name") or sandbox.id
    for key, args in (
        # 只记录网络地址，不读取可能包含密钥的容器环境变量。
        ("runner_network", ("inspect", "--format", "{{json .NetworkSettings.Networks}}", name)),
        ("runner_log", ("logs", "--tail", "120", name)),
        ("qemu_log", ("exec", name, "tail", "-c", "32768", "/run/shm/qemu.log")),
    ):
        try:
            report[key] = await docker_query(*args)
        except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
            report[key] = {"error": f"{type(exc).__name__}: {exc}"}
    directory = sandbox.metadata.get("control_host_dir")
    report["control"] = {}
    if directory:
        directory = Path(directory)
        for filename in ("heartbeat.json", "stopped.json", "diagnostics.json"):
            report["control"][filename] = read_control(directory, filename, directory.name)
    else:
        report["control"]["error"] = "independent guest control was not initialized"
    report["probe_history"] = sandbox.metadata.get("health_probe_history", [])
    target = destination / "qemu.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(target)
    return {"path": str(target), "guest": report["guest"]}


async def _inspect_windows_desktop(sandbox) -> dict[str, Any]:
    """Read recent Windows desktop events through the guest command endpoint."""
    observed_at = time.time()
    encoded = base64.b64encode(_WINDOWS_DESKTOP_PROBE.encode("utf-16-le")).decode("ascii")
    command = f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"
    try:
        async with asyncio.timeout(8):
            result = await sandbox.run_command(command, timeout=6)
        if result.returncode != 0:
            raise RuntimeError(f"guest command exited {result.returncode}: {result.stderr[:1000]}")
        if len(result.stdout) > _LIMIT:
            raise ValueError("Windows desktop probe output exceeded limit")
        details = json.loads(result.stdout.lstrip("\ufeff"))
        if not isinstance(details, dict) or not isinstance(details.get("security_log"), dict):
            raise TypeError("invalid Windows desktop diagnostic record")
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return {
            "status": "unavailable",
            "observed_at": observed_at,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {**details, "status": "collected", "observed_at": observed_at}


def main() -> None:
    """Read-only health/diagnostic CLI for an existing runner container."""
    import argparse
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("container")
    parser.add_argument("--output", type=Path, help="Persist diagnostics in this directory")
    parser.add_argument("--control-dir", type=Path, help="Host-side token-scoped control directory")
    arguments = parser.parse_args()
    metadata = {"container_name": arguments.container}
    if arguments.control_dir is not None:
        metadata["control_host_dir"] = str(arguments.control_dir)
    sandbox = SimpleNamespace(id=arguments.container, metadata=metadata)
    operation = (
        collect_diagnostics(sandbox, arguments.output)
        if arguments.output is not None
        else inspect_health(sandbox)
    )
    print(json.dumps(asyncio.run(operation), indent=2))


if __name__ == "__main__":
    main()
