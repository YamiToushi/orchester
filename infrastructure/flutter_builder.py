from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from dotenv import load_dotenv

from infrastructure.shell import run_command

load_dotenv()

WORKSPACE_ROOT = Path(os.environ.get("WORKSPACE_PATH", "D:/work"))
NGINX_HTML_ROOT = Path(os.environ.get("NGINX_HTML_ROOT", "C:/nginx/html"))
NGINX_BASE_URL = os.environ.get("NGINX_BASE_URL", "http://localhost").rstrip("/")


def _dart_package_name(name: str) -> str:
    """Convert any string to a valid Dart/Flutter package name (lowercase, underscores)."""
    name = name.lower()
    name = re.sub(r"[^a-z0-9_]", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_") or "flutter_app"
    if name[0].isdigit():
        name = "app_" + name
    return name


class FlutterBuilder:
    def __init__(self, project_name: str):
        self.project_name = project_name
        self.package_name = _dart_package_name(project_name)
        self.project_dir = WORKSPACE_ROOT / project_name

    async def create_scaffold(self) -> tuple[int, str]:
        """Run flutter create . inside the project directory (without pub get)."""
        self.project_dir.mkdir(parents=True, exist_ok=True)
        code, stdout, stderr = await run_command(
            f'cd /d "{self.project_dir}" && flutter create . --no-pub --project-name {self.package_name} --platforms=android,web',
            timeout=120.0,
        )
        return code, (stdout + "\n" + stderr).strip()

    async def analyze(self) -> tuple[int, str]:
        """
        Run `flutter analyze` and return (exit_code, issues_text).
        exit_code 0 = clean, non-zero = errors present.
        Output is filtered to only the error/warning lines (not the header boilerplate).
        """
        code, stdout, stderr = await run_command(
            f'cd /d "{self.project_dir}" && flutter analyze --no-pub',
            timeout=120.0,
        )
        combined = (stdout + "\n" + stderr).strip()
        # Keep only lines that mention a file path (errors/warnings)
        error_lines = [
            line for line in combined.splitlines()
            if any(ind in line for ind in ("error •", "warning •", "info •", ".dart:"))
        ]
        return code, "\n".join(error_lines) if error_lines else combined

    async def pub_get(self) -> tuple[int, str]:
        """Fetch all dependencies declared in pubspec.yaml."""
        code, stdout, stderr = await run_command(
            f'cd /d "{self.project_dir}" && flutter pub get',
            timeout=240.0,
        )
        return code, (stdout + "\n" + stderr).strip()

    async def build_apk(self) -> tuple[int, str, Path | None]:
        """Build release APK. Returns (exit_code, combined_log, apk_path_or_None)."""
        code, stdout, stderr = await run_command(
            f'cd /d "{self.project_dir}" && flutter build apk --release',
            timeout=600.0,
        )
        log = (stdout + "\n" + stderr).strip()
        apk = (
            self.project_dir
            / "build"
            / "app"
            / "outputs"
            / "flutter-apk"
            / "app-release.apk"
        )
        return code, log, apk if apk.exists() else None

    async def build_web(self) -> tuple[int, str, Path | None]:
        """Build release web bundle. Returns (exit_code, combined_log, web_dir_or_None)."""
        code, stdout, stderr = await run_command(
            f'cd /d "{self.project_dir}" && flutter build web --release',
            timeout=300.0,
        )
        log = (stdout + "\n" + stderr).strip()
        web_dir = self.project_dir / "build" / "web"
        return code, log, web_dir if web_dir.exists() else None

    def deploy_to_nginx(self, web_build_dir: Path) -> str | None:
        """
        Copy web build directory into nginx's html root.
        Returns the public URL, or None if nginx is not configured / not found.
        """
        if not NGINX_HTML_ROOT.exists():
            return None
        dest = NGINX_HTML_ROOT / self.package_name
        if dest.exists():
            shutil.rmtree(str(dest))
        shutil.copytree(str(web_build_dir), str(dest))
        return f"{NGINX_BASE_URL}/{self.package_name}"
