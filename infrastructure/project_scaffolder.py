from __future__ import annotations

from pathlib import Path

from infrastructure.shell import run_command
from infrastructure.config import WORKSPACE_PATH as WORKSPACE_ROOT


class ProjectScaffolder:
    """
    Creates a runnable project skeleton BEFORE agents write their files.
    Agent-generated files are written on top — overwriting scaffold placeholders
    with real implementations — so the project is always in a runnable state.
    """

    def __init__(self, project_name: str, tech_stack: list[str]):
        self.project_name = project_name
        self.project_dir = WORKSPACE_ROOT / project_name
        ts = " ".join(tech_stack).lower()
        self.is_flutter = "flutter" in ts
        self.is_python  = any(k in ts for k in ("python", "fastapi", "flask", "django"))
        self.is_dotnet  = any(k in ts for k in (".net", "asp", "c#", "dotnet"))
        self.is_react   = "react" in ts
        # CLI Python: pure Python with no web framework — minimal scaffold only
        self.is_python_cli = self.is_python and not any(
            k in ts for k in ("fastapi", "flask", "django", "web", "api", "rest", "http")
        )

    async def scaffold(self) -> tuple[bool, str]:
        """
        Run the appropriate scaffold command/generator.
        Returns (success, log_message).
        """
        if self.is_flutter:
            return await self._scaffold_flutter()
        if self.is_python_cli:
            return self._scaffold_python_cli()
        if self.is_python:
            return self._scaffold_python()
        if self.is_dotnet:
            return await self._scaffold_dotnet()
        if self.is_react:
            return await self._scaffold_react()
        # Generic: just make sure the directory exists
        self.project_dir.mkdir(parents=True, exist_ok=True)
        return True, "Created project directory."

    # ── Flutter ──────────────────────────────────────────────────────────────

    async def _scaffold_flutter(self) -> tuple[bool, str]:
        import re
        pkg = self.project_name.lower()
        pkg = re.sub(r"[^a-z0-9_]", "_", pkg)
        pkg = re.sub(r"_+", "_", pkg).strip("_") or "flutter_app"
        if pkg[0].isdigit():
            pkg = "app_" + pkg

        # Create the project directory first, then run flutter create . inside it
        self.project_dir.mkdir(parents=True, exist_ok=True)
        code, stdout, stderr = await run_command(
            f'cd /d "{self.project_dir}" && flutter create . --no-pub --project-name {pkg} --platforms=android,web',
            timeout=120.0,
        )
        log = (stdout + "\n" + stderr).strip()
        return code == 0, log

    # ── Python CLI (no web framework) ────────────────────────────────────────

    def _scaffold_python_cli(self) -> tuple[bool, str]:
        """
        Minimal scaffold for CLI/script Python projects.
        Just main.py + requirements.txt — no FastAPI, no .env, no venv structure.
        Agents overwrite these with real implementations.
        """
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self._write_if_missing("main.py",
            "# Entry point\n\n"
            "def main():\n"
            "    pass\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        self._write_if_missing("requirements.txt", "# No runtime dependencies\n")
        self._write_if_missing("run.bat",
            "@echo off\n"
            "python main.py\n"
            "pause\n"
        )
        self._write_if_missing("run.sh",
            "#!/bin/bash\n"
            "python3 main.py\n"
        )
        return True, "Python CLI scaffold created."

    # ── Python / FastAPI ─────────────────────────────────────────────────────

    def _scaffold_python(self) -> tuple[bool, str]:
        """
        Create the full Python package skeleton:
        - Virtual environment (venv/)
        - Empty placeholder files that agents overwrite with real implementations
        """
        # Create project dir first
        self.project_dir.mkdir(parents=True, exist_ok=True)

        dirs = [
            "app",
            "app/core",
            "app/api",
            "app/api/v1",
            "app/api/v1/endpoints",
            "app/services",
            "app/repositories",
            "app/models",
            "app/schemas",
            "app/middleware",
        ]
        for d in dirs:
            path = self.project_dir / d
            path.mkdir(parents=True, exist_ok=True)
            init = path / "__init__.py"
            if not init.exists():
                init.write_text("", encoding="utf-8")

        # Baseline files — agents will overwrite with real implementations
        self._write_if_missing("requirements.txt",
            "fastapi==0.111.0\n"
            "uvicorn[standard]==0.29.0\n"
            "sqlalchemy[asyncio]==2.0.30\n"
            "aiofiles==23.2.1\n"
            "pydantic-settings==2.2.1\n"
            "aiosqlite==0.20.0\n"
        )
        self._write_if_missing(".env.example",
            "DATABASE_URL=sqlite+aiosqlite:///./app.db\n"
            "DEBUG=true\n"
            "SECRET_KEY=change_me_before_production\n"
        )
        self._write_if_missing(".env",
            "DATABASE_URL=sqlite+aiosqlite:///./app.db\n"
            "DEBUG=true\n"
            "SECRET_KEY=change_me_before_production\n"
        )
        self._write_if_missing("app/core/config.py",
            "from pydantic_settings import BaseSettings, ConfigDict\n\n"
            "class Settings(BaseSettings):\n"
            "    model_config = ConfigDict(env_file='.env')\n"
            "    database_url: str = 'sqlite+aiosqlite:///./app.db'\n"
            "    debug: bool = False\n"
            "    secret_key: str = 'change_me'\n\n"
            "settings = Settings()\n"
        )
        self._write_if_missing("app/core/database.py",
            "from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession\n"
            "from sqlalchemy.orm import DeclarativeBase\n"
            "from app.core.config import settings\n\n"
            "engine = create_async_engine(settings.database_url, echo=settings.debug)\n"
            "AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)\n\n"
            "class Base(DeclarativeBase):\n"
            "    pass\n"
        )
        self._write_if_missing("app/core/dependencies.py",
            "from collections.abc import AsyncGenerator\n"
            "from sqlalchemy.ext.asyncio import AsyncSession\n"
            "from app.core.database import AsyncSessionLocal\n\n"
            "async def get_db() -> AsyncGenerator[AsyncSession, None]:\n"
            "    async with AsyncSessionLocal() as session:\n"
            "        yield session\n"
        )
        self._write_if_missing("app/middleware/exception_handler.py",
            "from fastapi import FastAPI, Request\n"
            "from fastapi.responses import JSONResponse\n\n"
            "def add_exception_handlers(app: FastAPI) -> None:\n"
            "    @app.exception_handler(Exception)\n"
            "    async def unhandled(_: Request, exc: Exception) -> JSONResponse:\n"
            "        return JSONResponse(status_code=500, content={'detail': str(exc)})\n"
        )
        self._write_if_missing("app/api/v1/router.py",
            "from fastapi import APIRouter\n\n"
            "router = APIRouter()\n"
        )
        self._write_if_missing("app/main.py",
            "from fastapi import FastAPI\n"
            "from app.api.v1.router import router\n"
            "from app.middleware.exception_handler import add_exception_handlers\n\n"
            "app = FastAPI(title='API')\n"
            "add_exception_handlers(app)\n"
            "app.include_router(router, prefix='/api/v1')\n"
        )
        self._write_if_missing("run.bat",
            "@echo off\n"
            "if not exist venv (\n"
            "    echo Creating virtual environment...\n"
            "    python -m venv venv\n"
            ")\n"
            "call venv\\Scripts\\activate.bat\n"
            "echo Installing dependencies...\n"
            "pip install -r requirements.txt\n"
            "echo.\n"
            "echo Server: http://localhost:8000\n"
            "echo Docs:   http://localhost:8000/docs\n"
            "uvicorn app.main:app --reload --host 0.0.0.0 --port 8000\n"
            "pause\n"
        )
        self._write_if_missing("run.sh",
            "#!/bin/bash\n"
            "if [ ! -d venv ]; then\n"
            "    python3 -m venv venv\n"
            "fi\n"
            "source venv/bin/activate\n"
            "pip install -r requirements.txt\n"
            "uvicorn app.main:app --reload --host 0.0.0.0 --port 8000\n"
        )
        self._write_if_missing("main.py",
            "# Entry point — delegates to the FastAPI app\n"
            "import uvicorn\n\n"
            "if __name__ == '__main__':\n"
            "    uvicorn.run('app.main:app', host='0.0.0.0', port=8000, reload=True)\n"
        )
        return True, "Python/FastAPI scaffold created."

    # ── .NET ─────────────────────────────────────────────────────────────────

    async def _scaffold_dotnet(self) -> tuple[bool, str]:
        safe = self.project_name.replace(" ", "_")
        code, stdout, stderr = await run_command(
            f'dotnet new webapi -n {safe} -o "{self.project_dir}" --no-restore',
            timeout=120.0,
        )
        log = (stdout + "\n" + stderr).strip()
        if code == 0:
            self._write_if_missing("run.bat",
                "@echo off\n"
                "echo Restoring packages...\n"
                f"dotnet restore\n"
                "echo Starting server...\n"
                f"dotnet run\n"
                "pause\n"
            )
            self._write_if_missing("run.sh",
                "#!/bin/bash\n"
                "dotnet restore\n"
                "dotnet run\n"
            )
        return code == 0, log

    # ── React ────────────────────────────────────────────────────────────────

    async def _scaffold_react(self) -> tuple[bool, str]:
        safe = self.project_name.replace(" ", "-").lower()
        code, stdout, stderr = await run_command(
            f'npm create vite@latest "{self.project_dir}" -- --template react-ts',
            timeout=120.0,
        )
        log = (stdout + "\n" + stderr).strip()
        if code == 0:
            self._write_if_missing("run.bat",
                "@echo off\n"
                "echo Installing npm packages...\n"
                "npm install\n"
                "echo Starting dev server...\n"
                "npm run dev\n"
                "pause\n"
            )
            self._write_if_missing("run.sh",
                "#!/bin/bash\n"
                "npm install\n"
                "npm run dev\n"
            )
        return code == 0, log

    # ── helpers ──────────────────────────────────────────────────────────────

    def _write_if_missing(self, relative: str, content: str) -> None:
        path = self.project_dir / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
