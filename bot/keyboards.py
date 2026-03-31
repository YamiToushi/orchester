from __future__ import annotations

from telegram import InlineKeyboardButton, InlineKeyboardMarkup


def plan_approval_keyboard(project_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Approve", callback_data=f"approve:{project_id}"),
            InlineKeyboardButton("✏️ Edit", callback_data=f"edit:{project_id}"),
            InlineKeyboardButton("❌ Reject", callback_data=f"reject:{project_id}"),
        ]
    ])


def rerun_keyboard(project_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🔄 Re-run", callback_data=f"rerun:{project_id}")]
    ])


def fix_approval_keyboard(fix_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Approve", callback_data=f"approve_fix:{fix_id}"),
            InlineKeyboardButton("❌ Reject", callback_data=f"reject_fix:{fix_id}"),
        ]
    ])
