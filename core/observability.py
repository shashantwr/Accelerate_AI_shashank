"""Agent observability logger.

Captures plan, reasoning, tool calls, inputs, outputs, and timing for every
agent invocation. Writes a structured JSON trace to data/traces/.

Usage in any agent:

    trace = AgentTrace("bronze_agent", run_id)
    trace.set_input(input_files=input_files, sttm_path=sttm_path)
    result = agent.invoke(...)
    trace.extract_from_messages(result.get("messages", []))
    trace.set_output(output_paths=output_paths).complete()
"""

import json
import time
from datetime import datetime, timezone
from typing import Any

from core.config import TRACES_DIR
from core.audit import get_logger

_logger = get_logger("fin_expenses.observe")


class AgentTrace:
    """Collects full observability data for a single agent invocation."""

    def __init__(self, agent_name: str, run_id: str):
        self.agent_name = agent_name
        self.run_id = run_id
        self.start_time = time.time()
        self.trace: dict[str, Any] = {
            "agent": agent_name,
            "run_id": run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "input": {},
            "plan": "",
            "tool_calls": [],
            "reasoning_steps": [],
            "output": {},
            "duration_seconds": 0.0,
            "status": "started",
        }
        _logger.debug(f"[{run_id[:8]}] Trace started: {agent_name}")

    def set_input(self, **kwargs) -> "AgentTrace":
        self.trace["input"] = {k: v for k, v in kwargs.items()}
        return self

    def set_plan(self, plan: str) -> "AgentTrace":
        self.trace["plan"] = plan
        return self

    def set_output(self, **kwargs) -> "AgentTrace":
        self.trace["output"] = {k: v for k, v in kwargs.items()}
        return self

    def extract_from_messages(self, messages: list) -> "AgentTrace":
        """Parse LangGraph message history to extract plan, tool calls, and reasoning."""
        tool_calls: list[dict] = []
        reasoning_steps: list[dict] = []
        plan_text: str = ""

        for msg in messages:
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "")

            if msg_type == "HumanMessage":
                if isinstance(content, str) and content.strip():
                    reasoning_steps.append({
                        "role": "task_input",
                        "content": content.strip()[:400],
                    })

            elif msg_type == "AIMessage":
                raw_tool_calls = getattr(msg, "tool_calls", []) or []
                for tc in raw_tool_calls:
                    tool_calls.append({
                        "tool": (
                            tc.get("name", "unknown")
                            if isinstance(tc, dict)
                            else getattr(tc, "name", "unknown")
                        ),
                        "args": (
                            tc.get("args", {})
                            if isinstance(tc, dict)
                            else getattr(tc, "args", {})
                        ),
                    })
                if isinstance(content, str) and content.strip():
                    reasoning_steps.append({
                        "role": "ai_reasoning",
                        "content": content.strip()[:600],
                    })
                    if not plan_text and len(content.strip()) > 20:
                        plan_text = content.strip()[:600]

            elif msg_type == "ToolMessage":
                tool_name = getattr(msg, "name", "unknown_tool")
                raw = content if isinstance(content, str) else str(content)
                preview = raw[:400] + "..." if len(raw) > 400 else raw
                reasoning_steps.append({
                    "role": "tool_result",
                    "tool": tool_name,
                    "content": preview,
                })

        self.trace["tool_calls"] = tool_calls
        self.trace["reasoning_steps"] = reasoning_steps
        if plan_text and not self.trace["plan"]:
            self.trace["plan"] = plan_text

        return self

    def complete(self, status: str = "success") -> dict:
        """Finalise the trace, append to disk, log a summary line."""
        self.trace["duration_seconds"] = round(time.time() - self.start_time, 3)
        self.trace["status"] = status
        self._save()
        self._log_summary()
        return self.trace

    def fail(self, error: str) -> dict:
        self.trace["error"] = error
        _logger.error(f"[{self.run_id[:8]}] Agent FAILED: {self.agent_name} — {error}")
        return self.complete(status="failed")

    def _save(self):
        path = TRACES_DIR / f"trace_{self.agent_name}_{self.run_id[:8]}.json"
        existing: list = []
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                existing = data if isinstance(data, list) else [data]
            except Exception:
                existing = []
        existing.append(self.trace)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, default=str)

    def _log_summary(self):
        d = self.trace["duration_seconds"]
        tools_called = [t["tool"] for t in self.trace["tool_calls"]]
        steps = len(self.trace["reasoning_steps"])
        msg = (
            f"[{self.run_id[:8]}] {self.agent_name} | status={self.trace['status']} "
            f"duration={d}s tools={tools_called} steps={steps}"
        )
        if self.trace["status"] == "success":
            _logger.info(msg)
        else:
            _logger.error(msg)
        if self.trace.get("plan"):
            _logger.debug(f"[{self.run_id[:8]}] {self.agent_name} plan: {self.trace['plan'][:150]}")
