from __future__ import annotations

import asyncio
import html as _html
import io

from telegram import Update
from telegram.ext import ContextTypes, ConversationHandler
from telegram.constants import ParseMode

from infrastructure.database import AsyncSessionFactory
from infrastructure.repositories.project_repo import ProjectRepository
from infrastructure.repositories.conversation_repo import ConversationRepository
from infrastructure.workspace import WorkspaceService
from infrastructure.shell import run_command
from orchestration.orchestrator import OrchestratorService
from orchestration.exceptions import PipelineAbortedException, SecurityGateException
from contracts.architecture_plan import ArchitecturePlan
from contracts.task_decomposition import TaskDecomposition
from agents.yoru import YoruAgent
from bot.keyboards import plan_approval_keyboard, rerun_keyboard, fix_approval_keyboard
from bot.formatters import format_plan, format_artifacts_summary
from bot.i18n import detect_lang, translate
from bot.voice import transcribe
from infrastructure.ollama_client import OllamaClient
from infrastructure.learning import extract_yami_profile
from infrastructure.config import CEO_NAME, WORKSPACE_PATH, load_agents_config, get_model
import bot.status_tracker as tracker

# Shared Ollama instance for translations (lightweight, no model loaded here)
_ollama = OllamaClient()

AWAITING_EDIT = 1

_pending_plans: dict[str, tuple[TaskDecomposition, ArchitecturePlan]] = {}
_chat_pending_project: dict[int, str] = {}
_chat_message_count: dict[int, int] = {}  # track messages per chat for profile extraction
_PROFILE_EXTRACT_EVERY = 10  # extract CEO profile every N messages
_pending_deletes: dict[int, str] = {}  # chat_id → folder_name awaiting delete confirmation
_pending_fixes: dict[str, dict] = {}  # fix_id → {folder_name, bug_report, plan_text, project_dir, chat_id}




def _build_workspace_context() -> str:
    """Return a real-time snapshot of the workspace for injection into the manager's context."""
    root = WorkspaceService().root
    ws_label = str(WORKSPACE_PATH)
    if not root.exists():
        return f"Current workspace ({ws_label}): directory does not exist yet."

    items = list(root.iterdir())
    if not items:
        return f"Current workspace ({ws_label}): completely empty — no files or folders."

    lines = [f"Current workspace ({ws_label}): {len(items)} item(s):"]
    for item in sorted(items)[:40]:
        if item.is_dir():
            file_count = sum(1 for f in item.rglob("*") if f.is_file())
            lines.append(f"  [folder] {item.name}/ — {file_count} file(s)")
        else:
            size = item.stat().st_size
            lines.append(f"  [file]   {item.name} — {size} bytes")
    return "\n".join(lines)


async def _yoru_chat(chat_id: int, user_text: str, status_context: str | None = None):
    """Load full history from DB, call Yoru, persist both turns. Returns (reply, project_description, action, intent, review_content)."""
    workspace_context = _build_workspace_context()
    full_context = workspace_context
    if status_context:
        full_context += f"\n\n{status_context}"

    async with AsyncSessionFactory() as session:
        conv_repo = ConversationRepository(session)
        await conv_repo.append(chat_id, "user", user_text)
        history = await conv_repo.load(chat_id)
        yoru = YoruAgent(session)
        reply, project_description, action, intent, review_content = await yoru.chat(history, status_context=full_context)
        await conv_repo.append(chat_id, "assistant", reply)
    return reply, project_description, action, intent, review_content


async def _handle_workspace_action(action: dict, chat_id: int, message) -> None:
    reply_fn = message.reply_text
    workspace = WorkspaceService()
    action_type = action.get("type")

    if action_type == "create_folder":
        folder_name = action.get("folder_name", "").strip()
        if not folder_name:
            await reply_fn("Couldn't figure out the folder name.")
            return
        path = workspace.ensure_project_dir(folder_name)
        async with AsyncSessionFactory() as session:
            await ConversationRepository(session).append(chat_id, "assistant", f"Created folder at {path}.")
        await reply_fn(f"Done — `{path}`", parse_mode=ParseMode.MARKDOWN)

    elif action_type == "delete_folder":
        folder_name = action.get("folder_name", "").strip()
        if not folder_name:
            await reply_fn("Couldn't figure out which folder to delete.")
            return
        # Sanity check: a valid folder name is short and has no spaces or sentence punctuation.
        # If it looks like a plan summary or sentence the model hallucinated, reject it.
        if len(folder_name) > 60 or "." in folder_name or folder_name.count(" ") > 3:
            await reply_fn(
                "I couldn't identify a clear folder name to delete. Please say exactly: `delete <folder name>`",
                parse_mode=ParseMode.MARKDOWN,
            )
            return
        # Always ask for confirmation before deleting — never delete silently
        _pending_deletes[chat_id] = folder_name
        await reply_fn(
            f"⚠️ About to permanently delete `{folder_name}`.\nReply **yes** to confirm or **no** to cancel.",
            parse_mode=ParseMode.MARKDOWN,
        )

    elif action_type == "send_file":
        from pathlib import Path
        import io as _io
        file_path_str = action.get("file_path", "").strip()
        root = WorkspaceService().root

        # Resolve file: try exact path, then relative to D:\work, then fuzzy match by name
        candidates: list[Path] = []
        if file_path_str:
            p = Path(file_path_str)
            if p.is_file():
                candidates = [p]
            elif (root / file_path_str).is_file():
                candidates = [root / file_path_str]
            else:
                # Fuzzy: find any file in D:\work whose name contains the hint
                hint = Path(file_path_str).name.lower()
                candidates = [f for f in root.rglob("*") if f.is_file() and hint in f.name.lower()]

        # Fallback: send all files directly in D:\work root
        if not candidates:
            candidates = [f for f in root.iterdir() if f.is_file()]

        if not candidates:
            await reply_fn("No files found in the workspace.", parse_mode=ParseMode.MARKDOWN)
            return

        sent = []
        for file_path in candidates[:5]:
            if file_path.stat().st_size == 0:
                await reply_fn(f"`{file_path.name}` is empty (0 bytes).", parse_mode=ParseMode.MARKDOWN)
                continue
            buf = _io.BytesIO(file_path.read_bytes())
            await message.reply_document(document=buf, filename=file_path.name)
            sent.append(file_path.name)
        if sent:
            async with AsyncSessionFactory() as session:
                await ConversationRepository(session).append(chat_id, "assistant", f"Sent: {', '.join(sent)}")

    elif action_type == "build_apk":
        import io as _io_ba
        folder_name = action.get("folder_name", "").strip()
        if not folder_name:
            await reply_fn("Which project? Tell me the folder name.")
            return
        project_dir = workspace.project_dir(folder_name)
        if not project_dir.exists():
            await reply_fn(f"Project `{folder_name}` not found in workspace.", parse_mode=ParseMode.MARKDOWN)
            return
        build_msg = await reply_fn(f"🔨 Building APK for `{folder_name}` — this may take a few minutes...")
        from infrastructure.flutter_builder import FlutterBuilder
        builder = FlutterBuilder(folder_name)
        apk_code, apk_log, apk_path = await builder.build_apk()
        if apk_path and apk_path.exists():
            apk_size_mb = apk_path.stat().st_size / (1024 * 1024)
            apk_buf = _io_ba.BytesIO(apk_path.read_bytes())
            await message.reply_document(
                document=apk_buf,
                filename=f"{folder_name}.apk",
                caption=f"📱 {folder_name}.apk ({apk_size_mb:.1f} MB)",
            )
            try:
                await build_msg.delete()
            except Exception:
                pass
        else:
            tail = _html.escape(apk_log[-800:]) if apk_log else "(no output)"
            await reply_fn(f"❌ APK build failed (exit {apk_code}):\n<pre>{tail}</pre>", parse_mode=ParseMode.HTML)

    elif action_type == "run_command":
        command = action.get("command", "").strip()
        if not command:
            await reply_fn("No command specified.")
            return
        exit_code, stdout, stderr = await run_command(command)
        output = stdout or stderr or "(no output)"
        # Truncate for Telegram's 4096 char limit
        if len(output) > 3800:
            output = output[:3800] + "\n...(truncated)"
        result_note = f"Ran: `{command}`\nExit: {exit_code}\n```\n{output}\n```"
        async with AsyncSessionFactory() as session:
            repo = ConversationRepository(session)
            await repo.append(chat_id, "assistant", f"Ran command: {command}")
            # Save output as "user" so Yoru sees it as incoming data next turn
            await repo.append(chat_id, "user", f"[Command output — exit {exit_code}]:\n{output[:800]}")
        await reply_fn(result_note, parse_mode=ParseMode.MARKDOWN)


async def _extract_profile_background(chat_id: int) -> None:
    """Run in background — load conversation history and extract CEO profile facts."""
    try:
        async with AsyncSessionFactory() as session:
            history = await ConversationRepository(session).load(chat_id)
            await extract_yami_profile(history, _ollama, session)
    except Exception:
        pass  # non-critical — never crash the bot


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    from pathlib import Path
    chat_id = update.effective_chat.id
    if not CEO_NAME:
        # CEO name not configured — ask for it
        await update.message.reply_text(
            "Welcome to Orchester! I don't know your name yet.\n\n"
            "Set CEO_NAME in your .env file and restart, or type your name now:"
        )
        context.user_data["awaiting_ceo_name"] = True
        return
    # Clear stale conversation history so old entries don't leak into Yoru's context
    async with AsyncSessionFactory() as session:
        await ConversationRepository(session).clear(chat_id)
    await update.message.reply_text(f"Hey {CEO_NAME}! Ready when you are.")


async def cmd_workspace(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    workspace = WorkspaceService()
    projects = workspace.list_projects()
    ws_label = str(WORKSPACE_PATH)
    if not projects:
        await update.message.reply_text(f"`{ws_label}` is empty.", parse_mode=ParseMode.MARKDOWN)
        return
    lines = [f"📁 *{ws_label} — {len(projects)} project(s):*\n"]
    for p in projects[:20]:
        files = workspace.list_files(p)
        lines.append(f"• `{p}` — {len(files)} file(s)")
    if len(projects) > 20:
        lines.append(f"_...and {len(projects) - 20} more_")
    await update.message.reply_text("\n".join(lines), parse_mode=ParseMode.MARKDOWN)


async def cmd_team(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /team — ask every real agent what they can do, save answers to DB.
    Yoru then picks this up automatically via build_memory_context() on next call.
    """
    from infrastructure.learning import query_team_capabilities
    from infrastructure.ollama_client import OllamaClient

    msg = await update.message.reply_text("🤝 Querying team capabilities — this takes a minute...")
    done: list[str] = []

    async def on_progress(agent_key: str) -> None:
        done.append(agent_key.capitalize())
        try:
            await msg.edit_text(
                f"🤝 Querying team capabilities...\n✅ Done: {', '.join(done)}"
            )
        except Exception:
            pass

    async with AsyncSessionFactory() as session:
        results = await query_team_capabilities(
            ollama=OllamaClient(),
            session=session,
            on_progress=on_progress,
        )

    # Show a brief summary
    lines = ["✅ <b>Team capabilities saved to memory.</b>\n",
             "Yoru will use this automatically on every call.\n"]
    for r in results:
        cap_preview = r["capability"][:120].replace("<", "&lt;").replace(">", "&gt;")
        lines.append(f"<b>{r['name']}:</b> {cap_preview}…")

    await msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML)


async def cmd_agents(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    from infrastructure.ollama_client import OllamaClient
    client = OllamaClient()
    available = await client.list_models()

    agents_cfg = load_agents_config()
    lines = ["*Agent Status*\n"]
    for agent in agents_cfg:
        display = agent.get("display_name", agent.get("key", "?"))
        role_desc = agent.get("role", "").split("—")[0].strip()
        model = agent.get("model", "?")
        backend = agent.get("backend", "ollama")
        if backend != "ollama":
            status = f"🔵 via {backend}"
        else:
            status = "🟢 Ready" if model in available else "🔴 Not loaded"
        lines.append(f"*{display}* ({role_desc})\n  `{model}` — {status}")

    await update.message.reply_text("\n".join(lines), parse_mode=ParseMode.MARKDOWN)


async def cmd_addagent(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Interactive agent addition — guides user through adding a new agent to config/agents.json"""
    await update.message.reply_text(
        "To add an agent, edit <code>config/agents.json</code> and add an entry:\n\n"
        "<pre>{\n"
        '  "key": "unique_key",\n'
        '  "display_name": "AgentName",\n'
        '  "role": "What this agent does",\n'
        '  "backend": "ollama",\n'
        '  "model": "model-name:tag",\n'
        '  "ollama_url": "http://localhost:11434",\n'
        '  "api_key": null\n'
        "}</pre>\n\n"
        "Then restart the bot. Use <code>/agents</code> to verify all agents are reachable.",
        parse_mode=ParseMode.HTML,
    )


async def _process_message(chat_id: int, user_text: str, message) -> None:
    """
    Core message processing: language detection → translate to English →
    Yoru chat → translate reply back. No hardcoded trigger lists — Yoru detects all intent.
    """
    # ── Delete confirmation gate ─────────────────────────────────────────────
    if chat_id in _pending_deletes:
        folder_name = _pending_deletes.pop(chat_id)
        answer = user_text.strip().lower()
        confirmed = answer in ("yes", "y", "ha", "да", "ok", "confirm", "delete it", "yes delete")
        if confirmed:
            workspace = WorkspaceService()
            deleted = workspace.delete_folder(folder_name)
            note = f"Deleted `{folder_name}`." if deleted else f"`{folder_name}` not found."
            async with AsyncSessionFactory() as session:
                await ConversationRepository(session).append(chat_id, "assistant", note)
            await message.reply_text(note, parse_mode=ParseMode.MARKDOWN)
        else:
            await message.reply_text(f"Cancelled — `{folder_name}` was not deleted.", parse_mode=ParseMode.MARKDOWN)
        return

    # Detect language and translate user message to English for Yoru
    lang = detect_lang(user_text)
    english_text = await translate(user_text, "en", _ollama) if lang != "en" else user_text

    # Inject pending-plan status so Yoru knows when to return approve_plan intent
    live_status = tracker.get_status_for_chat(chat_id)
    status_context = live_status.summary() if live_status else None
    pending_project_id = _chat_pending_project.get(chat_id)
    if pending_project_id and pending_project_id in _pending_plans:
        plan_note = f"NOTE: There is a plan awaiting {CEO_NAME or 'CEO'}'s approval right now."
        status_context = (status_context + "\n" + plan_note) if status_context else plan_note

    reply_en, project_description, action, intent, review_content = await _yoru_chat(chat_id, english_text, status_context)

    # ── Fallback: catch Yoru misclassifying project requests as create_folder ──
    # qwen2.5:7b sometimes emits workspace_action/create_folder for "create a flutter app"
    if intent == "workspace_action" and action and action.get("type") == "create_folder":
        _PROJECT_KEYWORDS = (
            "app", "application", "flutter", "react", "api", "website", "system",
            "tool", "software", "mobile", "backend", "frontend", "dashboard",
            "platform", "service", "bot", "game", "calculator", "todo", "chat",
        )
        _FOLDER_WORDS = ("folder", "directory", "workspace folder", "mkdir")
        lower_msg = english_text.lower()
        has_project_kw = any(kw in lower_msg for kw in _PROJECT_KEYWORDS)
        has_folder_kw = any(kw in lower_msg for kw in _FOLDER_WORDS)
        if has_project_kw and not has_folder_kw:
            # Reclassify as project — use original message as description
            intent = "project"
            project_description = english_text
            action = None
            reply_en = "Got it — planning the project now."

    # Increment message counter; trigger profile extraction every N messages
    _chat_message_count[chat_id] = _chat_message_count.get(chat_id, 0) + 1
    if _chat_message_count[chat_id] % _PROFILE_EXTRACT_EVERY == 0:
        asyncio.create_task(_extract_profile_background(chat_id))

    # Translate Yoru's reply back — skip translation for very short replies to avoid garbage
    if lang != "en" and len(reply_en) > 20:
        reply_local = await translate(reply_en, lang, _ollama)
    else:
        reply_local = reply_en

    # Approve plan intent — Yoru detected approval
    if intent == "approve_plan" and pending_project_id and pending_project_id in _pending_plans:
        await message.reply_text(reply_local)
        _chat_pending_project.pop(chat_id, None)
        asyncio.create_task(_run_pipeline(project_id=pending_project_id, message=message))
        return

    # Code review intent — send to Riku
    if intent == "code_review" and review_content:
        await message.reply_text(reply_local)
        asyncio.create_task(_run_code_review(review_content, message))
        return

    # Fix existing project — route to Kiro on disk
    if intent == "fix_project" and action and action.get("type") == "fix_project":
        folder_name = action.get("folder_name", "").strip()
        bug_report = action.get("bug_report", user_text).strip()
        if folder_name:
            await message.reply_text(reply_local)
            asyncio.create_task(_plan_kiro_fix(folder_name, bug_report, message, chat_id))
            return
        await message.reply_text("Which project should I fix? Tell me the folder name.")
        return

    if action:
        await message.reply_text(reply_local)
        await _handle_workspace_action(action, chat_id, message)
        return

    if project_description is None:
        await message.reply_text(reply_local)
        return

    # Project intent — acknowledge then kick off planning
    await message.reply_text(reply_local)

    async with AsyncSessionFactory() as session:
        project_repo = ProjectRepository(session)
        project = await project_repo.create(
            name=project_description[:100],
            description=project_description,
            telegram_chat_id=chat_id,
        )
        orchestrator = OrchestratorService(session)

        try:
            tracker.start_project(project.id, project_description[:60], chat_id)
            tracker.set_stage(project.id, "planning")

            decomposition, plan = await orchestrator.decompose_and_plan(project.id, project_description)
            _pending_plans[project.id] = (decomposition, plan)
            _chat_pending_project[chat_id] = project.id
            tracker.set_stage(project.id, "awaiting_approval")

            plan_text = format_plan(decomposition, plan)
            await message.reply_text(
                plan_text,
                parse_mode=ParseMode.HTML,
                reply_markup=plan_approval_keyboard(project.id),
            )
            await project_repo.update_status(project.id, "awaiting_approval")
        except Exception as e:
            await message.reply_text(f"Planning failed: {e}")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    from pathlib import Path
    chat_id = update.effective_chat.id
    message = update.message
    user_text = message.text.strip()

    if not user_text:
        return

    # ── CEO name capture flow ────────────────────────────────────────────────
    if context.user_data.get("awaiting_ceo_name"):
        name = user_text.strip()
        if name:
            env_path = Path(".env")
            lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
            updated = False
            for i, line in enumerate(lines):
                if line.startswith("CEO_NAME="):
                    lines[i] = f"CEO_NAME={name}"
                    updated = True
            if not updated:
                lines.append(f"CEO_NAME={name}")
            env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            context.user_data.pop("awaiting_ceo_name", None)
            await message.reply_text(
                f"Got it! I'll call you {name}.\n"
                "Restart the bot for the name to take full effect, or keep going — "
                "I'll use it right away."
            )
        return

    # Route to edit handler when an edit is in progress
    if context.user_data.get("editing_project"):
        await handle_edit_reply(update, context)
        return

    await _process_message(chat_id, user_text, update.message)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    voice_file = await update.message.voice.get_file()
    ogg_bytes = await voice_file.download_as_bytearray()

    transcribed, lang = await transcribe(bytes(ogg_bytes))
    if not transcribed:
        await update.message.reply_text("Couldn't understand the audio. Please try again or send a text message.")
        return

    # Echo back what was heard so user can confirm
    await update.message.reply_text(f"[{lang.upper()}] {transcribed}")

    await _process_message(chat_id, transcribed, update.message)


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()

    action, project_id = query.data.split(":", 1)
    chat_id = query.message.chat_id

    if action == "approve":
        await query.edit_message_reply_markup(reply_markup=None)
        _chat_pending_project.pop(chat_id, None)
        asyncio.create_task(_run_pipeline(project_id, query.message))

    elif action == "approve_fix":
        await query.edit_message_reply_markup(reply_markup=None)
        asyncio.create_task(_execute_kiro_fix(project_id, query.message))

    elif action == "reject_fix":
        await query.edit_message_reply_markup(reply_markup=None)
        _pending_fixes.pop(project_id, None)
        await query.message.reply_text("Fix cancelled. Send the bug report again if you'd like a revised plan.")

    elif action == "edit":
        await query.edit_message_reply_markup(reply_markup=None)
        reply, _, _, _, _ = await _yoru_chat(chat_id, f"{CEO_NAME or 'CEO'} wants to edit the plan. Ask what changes in one sentence.")
        await query.message.reply_text(reply)
        context.user_data["editing_project"] = project_id

    elif action == "reject":
        await query.edit_message_reply_markup(reply_markup=None)
        _pending_plans.pop(project_id, None)
        _chat_pending_project.pop(chat_id, None)
        reply, _, _, _, _ = await _yoru_chat(chat_id, f"{CEO_NAME or 'CEO'} rejected the plan. Ask what they'd like instead, briefly.")
        await query.message.reply_text(reply)

    elif action == "rerun":
        await query.edit_message_reply_markup(reply_markup=None)
        asyncio.create_task(_run_pipeline(project_id, query.message))


async def handle_edit_reply(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    project_id = context.user_data.get("editing_project")
    chat_id = update.effective_chat.id

    if not project_id or project_id not in _pending_plans:
        reply, _, _, _, _ = await _yoru_chat(chat_id, f"No active plan to edit. Tell {CEO_NAME or 'CEO'} to send a new project.")
        await update.message.reply_text(reply)
        return ConversationHandler.END

    edit_text = update.message.text.strip()
    ack, _, _, _, _ = await _yoru_chat(chat_id, f"{CEO_NAME or 'CEO'} wants these changes: {edit_text}. Acknowledge and say Akira is revising.")
    await update.message.reply_text(ack)

    # Build combined description: original project + user's edits
    original_decomp, original_plan = _pending_plans[project_id]
    original_description = original_plan.summary or original_decomp.project_description
    combined_description = f"{original_description}\n\nUser-requested changes: {edit_text}"

    async with AsyncSessionFactory() as session:
        orchestrator = OrchestratorService(session)
        try:
            decomp, revised_plan = await orchestrator.decompose_and_plan(project_id, combined_description)
            _pending_plans[project_id] = (decomp, revised_plan)
            plan_text = format_plan(decomp, revised_plan)
            await update.message.reply_text(
                plan_text,
                parse_mode=ParseMode.HTML,
                reply_markup=plan_approval_keyboard(project_id),
            )
        except Exception as e:
            await update.message.reply_text(f"Revision failed: {e}")

    context.user_data.pop("editing_project", None)
    return ConversationHandler.END


def _format_review(report) -> list[str]:
    """
    Format a ReviewReport into a list of Telegram message strings.
    Splits into multiple messages because a full review easily exceeds Telegram's 4096 char limit.
    """
    from contracts.review_report import ReviewReport
    parts: list[str] = []

    # Message 1: Level + constraint compliance
    m1 = (
        f"*🧑‍💻 Programmer Level: {report.programmer_level}*\n"
        f"_{report.level_reasoning}_\n\n"
        f"*📋 Constraint Compliance*\n"
    )
    for c in report.constraint_compliance:
        m1 += f"{c}\n"
    parts.append(m1)

    # Message 2: What they did well + issues
    m2 = "*✅ What They Did Well*\n"
    for w in report.did_well:
        m2 += f"• {w}\n"
    m2 += "\n*🐛 Issues & Code Smells*\n"
    for issue in report.issues:
        m2 += f"\n*{issue.title}*\n"
        if issue.code_reference:
            m2 += f"  Code: `{issue.code_reference}`\n"
        m2 += f"  Problem: {issue.problem}\n"
        if issue.better_approach:
            m2 += f"  Better: {issue.better_approach}\n"
    parts.append(m2)

    # Message 3: Edge cases + code style + summary table
    m3 = "*⚠️ Edge Cases & Silent Failures*\n"
    for e in report.edge_cases:
        m3 += f"• {e}\n"
    m3 += f"\n*🎨 Code Style*\n{report.code_style}\n"
    t = report.summary_table
    m3 += (
        "\n*📊 Summary*\n"
        f"| Aspect | Rating |\n"
        f"|---|---|\n"
        f"| Logic Correctness | {t.logic_correctness} |\n"
        f"| Naming | {t.naming} |\n"
        f"| Project Structure | {t.project_structure} |\n"
        f"| Spec Compliance | {t.spec_compliance} |\n"
        f"| Edge Case Handling | {t.edge_case_handling} |\n"
        f"| Code Cleanliness | {t.code_cleanliness} |\n"
    )
    parts.append(m3)

    # Message 4: Final verdict
    parts.append(f"*🏁 Final Verdict*\n{report.final_verdict}")

    return parts


async def _run_code_review(content: str, message) -> None:
    """Run Riku on the submitted code and send the structured review back."""
    thinking_msg = await message.reply_text("🔍 Riku is reviewing the code...")
    try:
        import uuid as _uuid
        from agents.riku import RikuAgent
        from contracts.agent_input import AgentInput

        chat_id = message.chat_id if hasattr(message, "chat_id") else 0

        async with AsyncSessionFactory() as session:
            # Must create a project row first — agent_runs has FK to projects
            project_repo = ProjectRepository(session)
            project = await project_repo.create(
                name="code_review",
                description=content[:200],
                telegram_chat_id=chat_id,
            )
            riku = RikuAgent(session)
            agent_input = AgentInput(
                project_id=project.id,
                task_id=str(_uuid.uuid4()),
                target_agent="riku",
                instruction=content,
            )
            output = await riku.execute(agent_input)

        from contracts.review_report import ReviewReport
        report = ReviewReport.model_validate(output.payload)
        parts = _format_review(report)

        await thinking_msg.delete()
        for part in parts:
            if part.strip():
                await message.reply_text(part, parse_mode=ParseMode.MARKDOWN)

    except Exception as e:
        await thinking_msg.edit_text(f"❌ Review failed: {e}")


def _build_kiro_fix_instruction(folder_name: str, bug_report: str, project_dir) -> str:
    """
    Translate a user's natural-language bug report into a precise, code-level
    instruction for Kiro. Maps common Flutter bug patterns to exact fixes.
    """
    from pathlib import Path as _Path
    _dir = _Path(project_dir)
    is_flutter = (_dir / "pubspec.yaml").exists()

    lines = [
        f"Fix the following bugs in the '{folder_name}' project.",
        "Read every relevant file before changing it. Write complete corrected files.",
        "",
        f"USER BUG REPORT:\n{bug_report}",
        "",
        "EXACT FIXES REQUIRED:",
    ]

    report_lower = bug_report.lower()

    if is_flutter:
        # Safe area / fitting / status bar
        if any(k in report_lower for k in ("safe area", "fitting", "notch", "status bar", "cutoff", "not fit")):
            lines.append(
                "- SAFE AREA: In the screen's build() method, wrap the Scaffold (or its body) "
                "with SafeArea(child: ...). This prevents content from appearing under the "
                "status bar, notch, or navigation bar."
            )

        # Scroll on keyboard/button area
        if any(k in report_lower for k in ("scroll", "keyboard area", "button area", "swipe")):
            lines.append(
                "- NO SCROLL ON BUTTONS: Replace any GridView, ListView, or SingleChildScrollView "
                "wrapping the button pad with a Column of Expanded Rows. Each button row is an "
                "Expanded(child: Row(...)) and each button is Expanded inside that Row. "
                "The button pad widget must NOT return an Expanded itself — the parent screen "
                "gives it a fixed Expanded(flex: 3) slot. Remove any physics: or scrollable widget."
            )

        # Display not clearing / old number stays after operator
        if any(k in report_lower for k in ("not clear", "old number", "operator", "first number", "doesn't clear", "not clearing")):
            lines.append(
                "- DISPLAY CLEARS ON OPERATOR: In the operator handler (the if-block that handles "
                "'+', '-', '×', '÷'), set `_isNewOperation = true` (NOT false) at the end, "
                "BEFORE the return statement. This ensures the next digit typed after an operator "
                "replaces the display instead of appending to it. "
                "Also ensure `_previousValue = _displayValue` is set when no previous value exists."
            )

        # Generic remainder
        lines.append(
            "\nAfter applying the above fixes, verify the full file compiles "
            "(no missing imports, no broken references) and write the complete corrected file."
        )

    return "\n".join(lines)


async def _plan_kiro_fix(folder_name: str, bug_report: str, message, chat_id: int) -> None:
    """
    Planning phase: Yoru produces a structured fix plan, Kurai reviews it,
    then shows the plan to the user for approval before Kiro touches any file.
    """
    import uuid as _uuid

    workspace = WorkspaceService()
    project_dir = workspace.project_dir(folder_name)

    if not project_dir.exists():
        await message.reply_text(
            f"❌ Project folder `{folder_name}` not found in workspace.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    thinking_msg = await message.reply_text(
        f"🔍 Planning fixes for `{folder_name}`...", parse_mode=ParseMode.MARKDOWN
    )

    try:
        from agents.akira import AkiraAgent
        from contracts.agent_input import AgentInput
        from orchestration.kurai_gate import KuraiGate
        from contracts.architecture_plan import ArchitecturePlan

        async with AsyncSessionFactory() as session:
            project_repo = ProjectRepository(session)
            project = await project_repo.create(
                name=f"fix_{folder_name}"[:100],
                description=bug_report[:500],
                telegram_chat_id=chat_id,
            )
            project_id = project.id

            # Step 1: Akira produces a fix plan (reuses ArchitecturePlan contract)
            await thinking_msg.edit_text("🏗️ Akira is planning the fix approach...")
            akira = AkiraAgent(session)
            akira_input = AgentInput(
                project_id=project_id,
                task_id=str(_uuid.uuid4()),
                target_agent="akira",
                instruction=(
                    f"Create a minimal fix plan for an existing '{folder_name}' Flutter project. "
                    f"The user reported these bugs:\n\n{bug_report}\n\n"
                    "List only the exact files that need changing and what to change in each. "
                    "No new architecture — just targeted fixes."
                ),
                context={"project_dir": str(project_dir), "fix_mode": True},
            )
            akira_output = await akira.execute(akira_input)
            plan = ArchitecturePlan.model_validate(akira_output.payload)

            # Step 2: Kurai reviews the fix plan
            await thinking_msg.edit_text("🔍 Kurai is reviewing the fix plan...")
            kurai_gate = KuraiGate(session)
            decision = await kurai_gate.evaluate(project_id, plan)

        # Step 3: Format fix plan for user
        fix_id = project_id
        kiro_instruction = _build_kiro_fix_instruction(folder_name, bug_report, project_dir)

        _pending_fixes[fix_id] = {
            "folder_name": folder_name,
            "bug_report": bug_report,
            "kiro_instruction": kiro_instruction,
            "project_dir": str(project_dir),
            "chat_id": chat_id,
        }

        # Build readable plan summary
        plan_lines = [
            f"<b>🔧 Fix Plan — <code>{folder_name}</code></b>\n",
            f"<b>Summary:</b> {_html.escape(plan.summary)}\n",
            "<b>Reported bugs:</b>",
        ]
        for line in bug_report.strip().splitlines():
            if line.strip():
                plan_lines.append(f"  • {_html.escape(line.strip())}")

        if plan.tech_decisions:
            plan_lines.append("\n<b>Fix approach:</b>")
            for d in plan.tech_decisions[:5]:
                plan_lines.append(f"  🔑 {_html.escape(d)}")

        if decision.conditions:
            plan_lines.append("\n<b>⚠️ Kurai notes:</b>")
            for c in decision.conditions[:3]:
                plan_lines.append(f"  • {_html.escape(c)}")

        plan_text = "\n".join(plan_lines)

        await thinking_msg.delete()
        await message.reply_text(
            plan_text,
            parse_mode=ParseMode.HTML,
            reply_markup=fix_approval_keyboard(fix_id),
        )

    except Exception as e:
        await thinking_msg.edit_text(f"❌ Fix planning failed: {_html.escape(str(e)[:300])}")


async def _execute_kiro_fix(fix_id: str, message) -> None:
    """
    Execution phase: runs after user approves the fix plan.
    Kiro reads files, applies fixes, flutter analyze, build APK.
    """
    import uuid as _uuid

    fix_data = _pending_fixes.pop(fix_id, None)
    if not fix_data:
        await message.reply_text("Fix plan expired — please send the bug report again.")
        return

    folder_name = fix_data["folder_name"]
    kiro_instruction = fix_data["kiro_instruction"]
    project_dir_str = fix_data["project_dir"]
    chat_id = fix_data["chat_id"]

    from pathlib import Path as _Path
    project_dir = _Path(project_dir_str)

    progress_lines: list[str] = [f"🔧 Kiro is fixing `{folder_name}`..."]
    progress_msg = await message.reply_text(progress_lines[0])

    async def update_progress(line: str) -> None:
        progress_lines.append(line)
        try:
            await progress_msg.edit_text("\n".join(progress_lines[-12:]))
        except Exception:
            pass

    try:
        from agents.kiro import KiroAgent
        from contracts.agent_input import AgentInput

        async with AsyncSessionFactory() as session:
            project_repo = ProjectRepository(session)
            project = await project_repo.create(
                name=f"exec_{folder_name}"[:100],
                description=fix_data["bug_report"][:500],
                telegram_chat_id=chat_id,
            )
            kiro = KiroAgent(session)
            kiro_input = AgentInput(
                project_id=project.id,
                task_id=str(_uuid.uuid4()),
                target_agent="kiro",
                instruction=kiro_instruction,
                context={"project_dir": project_dir_str},
            )
            await kiro.execute(kiro_input)

        await update_progress("✅ Kiro applied all fixes.")

        # flutter analyze → Kiro fix loop
        if (project_dir / "pubspec.yaml").exists():
            from infrastructure.flutter_builder import FlutterBuilder
            builder = FlutterBuilder(folder_name)
            analyze_code, analyze_errors = await builder.analyze()
            error_count = len([l for l in analyze_errors.splitlines() if "error •" in l])
            if error_count > 0:
                await update_progress(f"⚠️ {error_count} compile error(s) — Kiro fixing...")
                async with AsyncSessionFactory() as session:
                    project_repo2 = ProjectRepository(session)
                    project2 = await project_repo2.create(
                        name=f"analyze_{folder_name}"[:100],
                        description="analyze fix",
                        telegram_chat_id=chat_id,
                    )
                    kiro2 = KiroAgent(session)
                    await kiro2.execute(AgentInput(
                        project_id=project2.id,
                        task_id=str(_uuid.uuid4()),
                        target_agent="kiro",
                        instruction="Fix these flutter analyze errors:\n\n" + analyze_errors[:4000],
                        context={"project_dir": project_dir_str},
                    ))
                await update_progress("✅ Analyze errors fixed.")
            else:
                await update_progress("✅ flutter analyze: no errors.")

            # Build and send APK
            await update_progress("🔨 Building APK...")
            apk_code, apk_log, apk_path = await builder.build_apk()
            if apk_path and apk_path.exists():
                apk_size_mb = apk_path.stat().st_size / (1024 * 1024)
                apk_buf = io.BytesIO(apk_path.read_bytes())
                await message.reply_document(
                    document=apk_buf,
                    filename=f"{folder_name}_fixed.apk",
                    caption=f"📱 {folder_name} — fixed APK ({apk_size_mb:.1f} MB)",
                )
                await update_progress("✅ APK built and sent.")
            else:
                tail = _html.escape((apk_log or "")[-600:])
                await update_progress(f"⚠️ APK build failed:\n{tail}")
        else:
            path_display = _html.escape(str(project_dir).replace(chr(92), "/"))
            await message.reply_text(
                f"✅ <b>Fixes applied to <code>{folder_name}</code></b>\n\n"
                f"📁 <code>{path_display}</code>",
                parse_mode=ParseMode.HTML,
            )

    except Exception as e:
        await update_progress(f"❌ Fix execution failed: {_html.escape(str(e)[:300])}")


async def _run_pipeline(project_id: str, message) -> None:
    if project_id not in _pending_plans:
        await message.reply_text("Plan not found — please send a new project description.")
        return

    decomp, plan = _pending_plans[project_id]

    progress_lines: list[str] = ["⏳ Starting pipeline..."]
    progress_msg = await message.reply_text(progress_lines[0])

    async def update_progress(new_line: str, replace_last: bool = False) -> None:
        if replace_last and progress_lines:
            progress_lines[-1] = new_line
        else:
            progress_lines.append(new_line)
        try:
            await progress_msg.edit_text("\n".join(progress_lines))
        except Exception:
            pass

    async def on_status(pid: str, status_msg: str) -> None:
        await update_progress(status_msg)

    from infrastructure.workspace import to_slug
    from infrastructure.project_scaffolder import ProjectScaffolder

    raw_name = decomp.project_name if decomp.project_name else plan.summary
    project_name = to_slug(raw_name)
    ts = " ".join(plan.tech_stack).lower()
    is_flutter = "flutter" in ts

    # ── STEP 1: Scaffold before agents run ───────────────────────────────────
    scaffolder = ProjectScaffolder(project_name, plan.tech_stack)
    await update_progress("🏗️ Creating project structure...")
    ok, scaffold_log = await scaffolder.scaffold()
    if not ok:
        await update_progress(f"⚠️ Scaffold had issues — continuing anyway:\n{scaffold_log[:200]}")

    async with AsyncSessionFactory() as session:
        orchestrator = OrchestratorService(session)
        try:
            # ── STEP 2: Agents write on top of the scaffold ───────────────────
            outputs, final_name = await orchestrator.run(
                project_id=project_id,
                user_request=decomp.project_description,
                approved_plan=plan,
                on_status=on_status,
                initial_folder_name=project_name,
            )
            _pending_plans.pop(project_id, None)

            workspace = WorkspaceService()
            project_name = final_name or project_name
            workspace_dir = workspace.project_dir(project_name)

            ts_lower = " ".join(plan.tech_stack).lower()
            _web_kw = ("fastapi", "flask", "django", "web", "rest", "http", "api")
            is_python_web = any(k in ts_lower for k in ("python", "fastapi", "flask", "django"))
            is_python_cli = (
                any(k in ts_lower for k in ("python",)) and
                not any(k in ts_lower for k in _web_kw + ("react", "flutter", "angular", "vue"))
            )

            if is_flutter:
                await _build_and_deliver_flutter(
                    outputs=outputs,
                    project_name=project_name,
                    workspace_dir=workspace_dir,
                    project_id=project_id,
                    message=message,
                    update_progress=update_progress,
                )
            elif is_python_cli:
                # CLI/script project — syntax check then just show path, no builds
                await _analyze_and_fix_python(
                    workspace_dir=workspace_dir,
                    project_id=project_id,
                    update_progress=update_progress,
                )
                await update_progress("✅ Pipeline complete!")
                path_display = _html.escape(str(workspace_dir).replace(chr(92), "/"))
                await message.reply_text(
                    f"✅ <b>{project_name}</b> is ready\n\n"
                    f"📁 <code>{path_display}</code>\n\n"
                    f"<i>Run: <code>python main.py</code></i>",
                    parse_mode=ParseMode.HTML,
                )
            else:
                # Python web API, .NET, React, etc — syntax check + artifact summary
                if is_python_web:
                    await _analyze_and_fix_python(
                        workspace_dir=workspace_dir,
                        project_id=project_id,
                        update_progress=update_progress,
                    )
                await update_progress("✅ Pipeline complete!")
                total = sum(1 for _ in workspace_dir.rglob("*") if _.is_file())
                path_display = _html.escape(str(workspace_dir).replace(chr(92), "/"))
                await message.reply_text(
                    f"✅ <b>{project_name}</b> is ready — {total} files\n\n"
                    f"📁 <code>{path_display}</code>",
                    parse_mode=ParseMode.HTML,
                )

        except PipelineAbortedException as e:
            await update_progress("🚫 Kurai stopped the pipeline.")
            await message.reply_text(e.reason, reply_markup=rerun_keyboard(project_id))

        except SecurityGateException as e:
            findings = "\n".join(f"• [{f.severity.upper()}] {f.category}" for f in e.findings)
            await update_progress("🔒 Shin blocked the pipeline.")
            await message.reply_text(findings, reply_markup=rerun_keyboard(project_id))

        except Exception as e:
            await update_progress(f"❌ Failed: {e}")
            await message.reply_text("Something went wrong. Tap below to retry.", reply_markup=rerun_keyboard(project_id))


async def _analyze_and_fix_python(workspace_dir, project_id: str, update_progress) -> None:
    """Run py_compile on all .py files and feed errors to Kiro (up to 3 rounds)."""
    import uuid as _uuid
    from infrastructure.database import AsyncSessionFactory
    from agents.kiro import KiroAgent
    from contracts.agent_input import AgentInput

    project_dir_str = str(workspace_dir)
    _MAX_ROUNDS = 3

    for _round in range(_MAX_ROUNDS):
        await update_progress(f"🔬 Checking Python syntax (round {_round + 1})...")
        errors: list[str] = []
        for py_file in workspace_dir.rglob("*.py"):
            if "venv" in py_file.parts:
                continue
            try:
                import py_compile as _pyc
                _pyc.compile(str(py_file), doraise=True)
            except Exception as exc:
                errors.append(f"{py_file.relative_to(workspace_dir)}: {exc}")

        if not errors:
            await update_progress("✅ Python syntax: no errors found.")
            break

        await update_progress(f"⚠️ {len(errors)} syntax error(s) — Kiro is fixing...")
        async with AsyncSessionFactory() as _sess:
            _kiro = KiroAgent(_sess)
            _kiro_input = AgentInput(
                project_id=project_id,
                task_id=str(_uuid.uuid4()),
                target_agent="kiro",
                instruction=(
                    "The following Python syntax errors were found by py_compile. "
                    "Read each affected file, fix ONLY the reported syntax errors, and write corrected files.\n\n"
                    "ERRORS:\n" + "\n".join(errors[:50])
                ),
                context={"project_dir": project_dir_str},
            )
            await _kiro.execute(_kiro_input)
    else:
        await update_progress(f"⚠️ Syntax errors remain after {_MAX_ROUNDS} fix rounds — continuing anyway")


async def _build_and_deliver_flutter(
    outputs: list,
    project_name: str,
    workspace_dir,
    project_id: str,
    message,
    update_progress,
) -> None:
    """
    After the code-gen pipeline (agents wrote files directly to disk):
    1. flutter analyze → Kiro fixes compile errors (up to 3 rounds)
    2. flutter pub get
    3. Build APK + Web
    4. Deploy web to nginx and send results to Telegram.
    """
    import uuid as _uuid
    from infrastructure.flutter_builder import FlutterBuilder
    from infrastructure.database import AsyncSessionFactory
    from agents.kiro import KiroAgent
    from contracts.agent_input import AgentInput

    builder = FlutterBuilder(project_name)
    project_dir_str = str(workspace_dir)

    total = sum(1 for _ in workspace_dir.rglob("*") if _.is_file())
    await update_progress(f"💾 {total} files in project")

    # ── Analyze → Kiro fix loop (max 3 rounds) ───────────────────────────────
    _MAX_ANALYZE_ROUNDS = 3
    for _round in range(_MAX_ANALYZE_ROUNDS):
        await update_progress(f"🔬 Running flutter analyze (round {_round + 1})...")
        analyze_code, analyze_errors = await builder.analyze()
        if analyze_code == 0:
            await update_progress("✅ flutter analyze: no issues found.")
            break

        error_count = len([l for l in analyze_errors.splitlines() if "error •" in l])
        if error_count == 0:
            await update_progress("✅ flutter analyze: warnings only, no errors — skipping Kiro.")
            break

        await update_progress(
            f"⚠️ flutter analyze found {error_count} error(s) — Kiro is fixing..."
        )

        async with AsyncSessionFactory() as _sess:
            _kiro = KiroAgent(_sess)
            _kiro_input = AgentInput(
                project_id=project_id,
                task_id=str(_uuid.uuid4()),
                target_agent="kiro",
                instruction=(
                    "The following compile errors were reported by `flutter analyze`. "
                    "Read each affected file, fix ONLY the reported errors, and write the corrected files. "
                    "Do not change anything unrelated to the errors.\n\n"
                    f"ERRORS:\n{analyze_errors[:4000]}"
                ),
                context={"project_dir": project_dir_str},
            )
            await _kiro.execute(_kiro_input)
    else:
        # All rounds exhausted — report remaining errors but continue to build anyway
        await update_progress(
            f"⚠️ analyze still has errors after {_MAX_ANALYZE_ROUNDS} fix rounds — attempting build anyway"
        )

    # Guard: restore safe SDK constraint in case Kiro/Hana corrupted it
    import re as _re
    _pubspec = workspace_dir / "pubspec.yaml"
    if _pubspec.exists():
        _pspec = _pubspec.read_text(encoding="utf-8")
        # Replace any sdk: '>=X.Y.Z' with a version higher than 3.0.0 back to safe range
        _pspec_fixed = _re.sub(
            r"(sdk\s*:\s*['\"])>=[\d.]+",
            r"\1>=3.0.0",
            _pspec,
        )
        if _pspec_fixed != _pspec:
            _pubspec.write_text(_pspec_fixed, encoding="utf-8")
            await update_progress("🔧 Restored pubspec.yaml SDK constraint to >=3.0.0 <4.0.0")

    # Step 3: flutter pub get
    await update_progress("📦 Running flutter pub get...")
    pub_code, pub_log = await builder.pub_get()
    if pub_code != 0:
        await update_progress(f"⚠️ pub get issues (exit {pub_code}) — attempting build anyway")

    # Step 4: Build APK
    await update_progress("🔨 Building Android APK (this may take a few minutes)...")
    apk_code, apk_log, apk_path = await builder.build_apk()

    # Step 5: Build Web
    await update_progress("🌐 Building Web bundle...")
    web_code, web_log, web_dir = await builder.build_web()

    # Step 6: Deploy web to nginx (if configured)
    web_url: str | None = None
    if web_dir and web_dir.exists():
        web_url = builder.deploy_to_nginx(web_dir)

    await update_progress("✅ Build stage complete!")

    # Show project location
    path_display = _html.escape(str(workspace_dir).replace(chr(92), "/"))
    total = sum(1 for _ in workspace_dir.rglob("*") if _.is_file())
    await message.reply_text(
        f"✅ <b>Flutter project ready</b> — {total} files\n\n"
        f"📁 <code>{path_display}</code>\n\n"
        f"<i>Open in your IDE or run <code>flutter run</code> inside the folder.</i>",
        parse_mode=ParseMode.HTML,
    )

    # Send APK
    if apk_path and apk_path.exists():
        apk_size_mb = apk_path.stat().st_size / (1024 * 1024)
        apk_buf = io.BytesIO(apk_path.read_bytes())
        await message.reply_document(
            document=apk_buf,
            filename=f"{project_name[:40]}.apk",
            caption=f"📱 Android APK ({apk_size_mb:.1f} MB) — install on your device",
        )
    else:
        tail = _html.escape(apk_log[-600:]) if apk_log else "(no output)"
        await message.reply_text(
            f"⚠️ APK build failed (exit {apk_code}):\n<pre>{tail}</pre>",
            parse_mode=ParseMode.HTML,
        )

    # Send web URL or web build info
    if web_url:
        await message.reply_text(
            f"🌐 Web app deployed at:\n<code>{_html.escape(web_url)}</code>",
            parse_mode=ParseMode.HTML,
        )
    elif web_dir and web_dir.exists():
        await message.reply_text(
            f"🌐 Web build ready at:\n<code>{_html.escape(str(web_dir).replace(chr(92), '/'))}</code>\n"
            f"<i>nginx not configured — set NGINX_HTML_ROOT in .env to deploy automatically</i>",
            parse_mode=ParseMode.HTML,
        )
    else:
        tail = _html.escape(web_log[-400:]) if web_log else "(no output)"
        await message.reply_text(
            f"⚠️ Web build failed (exit {web_code}):\n<pre>{tail}</pre>",
            parse_mode=ParseMode.HTML,
        )
