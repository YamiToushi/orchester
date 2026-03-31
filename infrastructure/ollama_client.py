from __future__ import annotations

import os
import json
from typing import AsyncIterator, Callable
from dataclasses import dataclass
import httpx
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.environ.get("OLLAMA_URL") or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


@dataclass
class OllamaMessage:
    role: str   # "system", "user", "assistant"
    content: str


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_BASE_URL, timeout: float = 1200.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def chat(self, model: str, messages: list[OllamaMessage], options: dict | None = None) -> str:
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
        }
        if options:
            payload["options"] = options
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
                content = data["message"]["content"]
                if not content or not content.strip():
                    raise ValueError(f"Ollama returned empty response for model '{model}'")
                return content
        except httpx.ConnectError:
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running: run 'ollama serve' in a terminal."
            )

    async def chat_with_tools(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        on_tool_call: Callable[[str, dict], str],
        options: dict | None = None,
        max_iterations: int = 40,
    ) -> tuple[str, list[dict]]:
        """
        Run a tool-calling loop with Ollama until the model produces a final
        text response (no tool_calls).

        on_tool_call(tool_name, arguments_dict) -> result_string is called
        synchronously for every tool the model requests.

        Returns (final_text_content, full_message_history).
        """
        msgs: list[dict] = list(messages)
        _force_stop_at = max(max_iterations - 4, 1)  # inject stop warning 4 iterations before limit

        for iteration in range(max_iterations):
            # Approaching limit — force the model to stop calling tools and output its final response
            if iteration == _force_stop_at:
                msgs.append({
                    "role": "user",
                    "content": (
                        "STOP all tool calls immediately. "
                        "You have read enough files. "
                        "Output your final JSON response RIGHT NOW based on what you have read so far."
                    ),
                })
            payload: dict = {
                "model": model,
                "messages": msgs,
                "tools": tools,
                "stream": False,
            }
            if options:
                payload["options"] = options

            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
            except httpx.ConnectError:
                raise RuntimeError(
                    f"Cannot connect to Ollama at {self.base_url}. "
                    "Make sure Ollama is running: run 'ollama serve' in a terminal."
                )

            message: dict = data["message"]
            msgs.append(message)

            tool_calls: list[dict] = message.get("tool_calls") or []
            if not tool_calls:
                content: str = (message.get("content") or "").strip()
                if not content:
                    raise ValueError(
                        f"Model '{model}' returned empty response with no tool calls"
                    )
                return content, msgs

            # Execute every tool call and append the result
            for tc in tool_calls:
                fn = tc.get("function", {})
                name: str = fn.get("name", "")
                arguments = fn.get("arguments", {})
                result = on_tool_call(name, arguments)
                msgs.append({"role": "tool", "content": str(result)})

        raise ValueError(
            f"Tool-calling loop exceeded {max_iterations} iterations for model '{model}'"
        )

    async def stream_chat(self, model: str, messages: list[OllamaMessage]) -> AsyncIterator[str]:
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    chunk = data.get("message", {}).get("content", "")
                    if chunk:
                        yield chunk
                    if data.get("done"):
                        break

    async def is_model_available(self, model: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                tags = response.json()
                models = [m["name"] for m in tags.get("models", [])]
                return model in models
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                tags = response.json()
                return [m["name"] for m in tags.get("models", [])]
        except Exception:
            return []
