from __future__ import annotations

import asyncio


async def run_command(command: str, timeout: float = 60.0) -> tuple[int, str, str]:
    """
    Run a shell command via PowerShell and return (exit_code, stdout, stderr).
    Commands run in the context of the local Windows machine.
    """
    proc = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        shell=True,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        return -1, "", f"Command timed out after {timeout}s"

    stdout = stdout_b.decode("utf-8", errors="replace").strip()
    stderr = stderr_b.decode("utf-8", errors="replace").strip()
    return proc.returncode, stdout, stderr
