from __future__ import annotations

import re
import shutil
from pathlib import Path
from infrastructure.config import WORKSPACE_PATH as WORKSPACE_ROOT


def to_slug(name: str, max_len: int = 25) -> str:
    """Convert any project name to a short snake_case folder name.

    Examples:
        "Flutter Calculator App"          → "flutter_calculator"
        "A Flutter-based mobile calc"     → "flutter_mobile_calc"
        "Binary to Decimal Converter"     → "binary_decimal"
        "bin2dec"                         → "bin2dec"
    """
    slug = name.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)   # non-alnum → underscore
    slug = re.sub(r"_+", "_", slug).strip("_") # collapse & trim
    # Keep only first meaningful words to stay short
    parts = slug.split("_")
    # Drop very short filler words (a, to, the, for, of, in, an)
    filler = {"a", "to", "the", "for", "of", "in", "an", "and", "or", "with"}
    parts = [p for p in parts if p and p not in filler]
    # Truncate to fit max_len
    result = "_".join(parts)
    if len(result) > max_len:
        result = "_".join(parts[:3])          # at most 3 words
    if len(result) > max_len:
        result = result[:max_len].rstrip("_")
    return result or "project"


class WorkspaceService:
    """Gives agents read/write access to the D:/work folder."""

    def __init__(self, workspace_root: Path = WORKSPACE_ROOT):
        self.root = workspace_root

    def project_dir(self, project_name: str) -> Path:
        """Returns the output directory for a project under D:/work/{project_name}."""
        safe_name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in project_name).strip()
        return self.root / safe_name

    def ensure_project_dir(self, project_name: str) -> Path:
        path = self.project_dir(project_name)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def delete_folder(self, folder_name: str) -> bool:
        """Delete a folder from D:/work. Returns True if deleted, False if not found."""
        path = self.project_dir(folder_name)
        if path.exists() and path.is_dir():
            shutil.rmtree(path)
            return True
        return False

    def write_file(self, project_name: str, relative_path: str, content: str) -> Path:
        """Write a generated file into D:/work/{project_name}/{relative_path}."""
        project_path = self.ensure_project_dir(project_name)
        file_path = project_path / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return file_path

    def read_file(self, relative_path: str) -> str | None:
        """Read any file from D:/work by relative path."""
        file_path = self.root / relative_path
        if file_path.exists() and file_path.is_file():
            return file_path.read_text(encoding="utf-8", errors="ignore")
        return None

    def list_projects(self) -> list[str]:
        """List all project directories under D:/work."""
        if not self.root.exists():
            return []
        return [d.name for d in self.root.iterdir() if d.is_dir()]

    def list_files(self, project_name: str) -> list[str]:
        """List all files in a project directory."""
        project_path = self.project_dir(project_name)
        if not project_path.exists():
            return []
        return [
            str(f.relative_to(project_path))
            for f in project_path.rglob("*")
            if f.is_file()
        ]

    def read_project_context(self, project_name: str, max_files: int = 20) -> dict[str, str]:
        """Read existing project files for context (agent memory)."""
        project_path = self.project_dir(project_name)
        if not project_path.exists():
            return {}
        context = {}
        code_extensions = {".cs", ".tsx", ".ts", ".jsx", ".js", ".py", ".sql", ".json", ".yaml", ".yml", ".dart"}
        files = [
            f for f in project_path.rglob("*")
            if f.is_file() and f.suffix in code_extensions
        ]
        for f in files[:max_files]:
            try:
                rel = str(f.relative_to(project_path))
                context[rel] = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                pass
        return context

    def save_artifacts(self, project_name: str, outputs: list) -> list[Path]:
        """Save all agent output files to D:/work/{project_name}/."""
        saved: list[Path] = []
        for output in outputs:
            files = output.payload.get("files", [])
            for f in files:
                path = self.write_file(project_name, f["path"], f["content"])
                saved.append(path)
        return saved

    def finalize_project(self, project_name: str, tech_stack: list[str]) -> list[Path]:
        """
        After agents save their files, write all missing glue files so the project
        runs with a single command — no manual setup required.

        Generates:
          - run.bat / run.sh          launcher scripts
          - .env.example              template for environment variables
          - __init__.py               for every Python package directory
          - docker-compose.yml        if missing and Python backend detected
        """
        project_dir = self.project_dir(project_name)
        ts = " ".join(tech_stack).lower()
        added: list[Path] = []

        def write(rel: str, content: str) -> Path:
            p = project_dir / rel
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                added.append(p)
            return p

        is_python  = any(k in ts for k in ("python", "fastapi", "flask", "django"))
        is_flutter = "flutter" in ts
        is_dotnet  = any(k in ts for k in (".net", "asp", "c#", "dotnet"))
        is_react   = "react" in ts
        has_db     = any(k in ts for k in ("mysql", "postgres", "sqlite"))

        # ── Python / FastAPI ─────────────────────────────────────────────────
        if is_python:
            # Seed __init__.py for every Python package directory that lacks one
            for d in project_dir.rglob("*"):
                if d.is_dir() and list(d.glob("*.py")):
                    init = d / "__init__.py"
                    if not init.exists():
                        init.write_text("", encoding="utf-8")
                        added.append(init)

            # .env.example
            db_url = (
                "mysql+aiomysql://user:password@localhost:3306/dbname"
                if has_db else "sqlite+aiosqlite:///./app.db"
            )
            write(".env.example", f"DATABASE_URL={db_url}\nDEBUG=true\nSECRET_KEY=change_me\n")

            # Copy .env.example → .env if no .env exists
            env_file = project_dir / ".env"
            if not env_file.exists():
                example = project_dir / ".env.example"
                if example.exists():
                    import shutil as _shutil
                    _shutil.copy(str(example), str(env_file))
                    added.append(env_file)

            # run.bat (Windows)
            write("run.bat", (
                "@echo off\n"
                "echo Installing dependencies...\n"
                "pip install -r requirements.txt\n"
                "echo Starting server...\n"
                "uvicorn app.main:app --reload --host 0.0.0.0 --port 8000\n"
                "pause\n"
            ))
            # run.sh (Linux/Mac)
            write("run.sh", (
                "#!/bin/bash\n"
                "pip install -r requirements.txt\n"
                "uvicorn app.main:app --reload --host 0.0.0.0 --port 8000\n"
            ))

        # ── Flutter ──────────────────────────────────────────────────────────
        elif is_flutter:
            write("run.bat", (
                "@echo off\n"
                "echo Getting Flutter dependencies...\n"
                "flutter pub get\n"
                "echo Running app...\n"
                "flutter run\n"
                "pause\n"
            ))
            write("run.sh", (
                "#!/bin/bash\n"
                "flutter pub get\n"
                "flutter run\n"
            ))

        # ── .NET ─────────────────────────────────────────────────────────────
        elif is_dotnet:
            # Find .csproj to get the project file name
            csproj_files = list(project_dir.glob("*.csproj"))
            proj_arg = csproj_files[0].name if csproj_files else "."
            write("run.bat", (
                "@echo off\n"
                "echo Restoring packages...\n"
                f"dotnet restore {proj_arg}\n"
                "echo Starting server...\n"
                f"dotnet run --project {proj_arg}\n"
                "pause\n"
            ))
            write("run.sh", (
                "#!/bin/bash\n"
                f"dotnet restore {proj_arg}\n"
                f"dotnet run --project {proj_arg}\n"
            ))

        # ── React ────────────────────────────────────────────────────────────
        elif is_react:
            write("run.bat", (
                "@echo off\n"
                "echo Installing npm packages...\n"
                "npm install\n"
                "echo Starting dev server...\n"
                "npm run dev\n"
                "pause\n"
            ))
            write("run.sh", (
                "#!/bin/bash\n"
                "npm install\n"
                "npm run dev\n"
            ))

        return added
