"""Agent with a tool-calling loop on Claude.

This is what separates an agent from a plain LLM call: the model decides which
tool to use and how many times, and the loop keeps going until it stops asking
for tools or the step budget runs out.

The client is injected so the loop can be tested without spending API credit.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .config import settings
from .retrieval import build_context, search

log = logging.getLogger(__name__)

# The assistant answers in Spanish: that is the product's audience. The prompt
# itself is written in Spanish so the model does not have to translate its own
# instructions at inference time.
SYSTEM = """Eres un asistente de información médica en español.

Reglas no negociables:
- Solo afirmas lo que esté en el contexto devuelto por tus herramientas. Si la
  información no está ahí, dices que no la tienes. No completas con conocimiento
  propio ni con suposiciones.
- No diagnosticas ni prescribes. Orientas e indicas cuándo acudir a consulta.
- Si hay señales de urgencia (dolor torácico, dificultad para respirar, pérdida de
  conciencia, sangrado abundante, déficit neurológico súbito), indicas atención
  inmediata antes que cualquier otra cosa.
- Citas la fuente entre corchetes, p. ej. [1], cuando uses un fragmento.
- Respondes en español, claro y breve.

Usa search_knowledge_base antes de responder cualquier pregunta clínica."""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_knowledge_base",
        "description": (
            "Semantic search over the medical knowledge base. Always use it before "
            "answering anything clinical. It may be called several times with "
            "different phrasings if the first one does not return what is needed."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, in natural language, with clinical terms where they apply.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_patient_history",
        "description": (
            "Returns the patient's chronic conditions, allergies and active medication. "
            "Use it when the answer could change because of an allergy or an interaction."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"patient_id": {"type": "string"}},
            "required": ["patient_id"],
        },
    },
    {
        "name": "schedule_reminder",
        "description": (
            "Schedules a follow-up reminder for the patient. Use it only if the patient "
            "asks for it or if follow-up is part of the guidance given."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "message": {"type": "string"},
                "when_iso": {"type": "string", "description": "ISO 8601, e.g. 2026-10-08T09:00:00-06:00"},
            },
            "required": ["patient_id", "message", "when_iso"],
        },
    },
]


class LLMClient(Protocol):
    def create(self, **kwargs) -> Any: ...


@dataclass
class Trace:
    """What the agent did. Without it there is nothing to debug or measure."""
    steps: int = 0
    tools_used: list[str] = field(default_factory=list)
    chunks_used: int = 0
    search_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    citations: list[str] = field(default_factory=list)


def _run_tool(name: str, args: dict, trace: Trace) -> str:
    if name == "search_knowledge_base":
        results, ms = search(args["query"])
        trace.search_ms += ms
        trace.chunks_used += len(results)
        trace.citations.extend(r.citation for r in results)
        return build_context(results)

    if name == "get_patient_history":
        # Integration point with the host application's patient store. An
        # explicit stub: returning made-up data here would be worse than empty.
        return json.dumps(
            {
                "patient_id": args["patient_id"],
                "status": "not_implemented",
                "note": "Wire this to your own patient store.",
            },
            ensure_ascii=False,
        )

    if name == "schedule_reminder":
        return json.dumps(
            {
                "status": "not_implemented",
                "note": "Wire this to your own reminder system.",
                "received": args,
            },
            ensure_ascii=False,
        )

    return f"Unknown tool: {name}"


def answer(
    question: str,
    client: LLMClient,
    patient_id: str | None = None,
    tools: list[dict] | None = None,
    runner: Callable[[str, dict, Trace], str] | None = None,
) -> tuple[str, Trace]:
    tools = tools if tools is not None else TOOLS
    runner = runner or _run_tool
    trace = Trace()

    user_content = question
    if patient_id:
        user_content = f"[patient_id: {patient_id}]\n{question}"
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]

    for _ in range(settings.max_agent_steps):
        trace.steps += 1
        response = client.create(
            model=settings.claude_model,
            max_tokens=1024,
            system=SYSTEM,
            tools=tools,
            messages=messages,
        )

        usage = getattr(response, "usage", None)
        if usage is not None:
            trace.input_tokens += getattr(usage, "input_tokens", 0) or 0
            trace.output_tokens += getattr(usage, "output_tokens", 0) or 0

        blocks = list(response.content)
        tool_uses = [b for b in blocks if getattr(b, "type", None) == "tool_use"]

        if getattr(response, "stop_reason", None) != "tool_use" or not tool_uses:
            text = "".join(
                getattr(b, "text", "") for b in blocks if getattr(b, "type", None) == "text"
            )
            return text.strip(), trace

        messages.append({"role": "assistant", "content": blocks})

        tool_results = []
        for u in tool_uses:
            trace.tools_used.append(u.name)
            try:
                output = runner(u.name, dict(u.input), trace)
            except Exception as exc:  # a failing tool must not kill the query
                log.exception("tool %s failed", u.name)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": u.id,
                     "content": f"Error running {u.name}: {exc}", "is_error": True}
                )
                continue
            tool_results.append(
                {"type": "tool_result", "tool_use_id": u.id, "content": output}
            )
        messages.append({"role": "user", "content": tool_results})

    return (
        "No pude completar la consulta en los pasos disponibles. "
        "Te recomiendo agendar una consulta con un médico.",
        trace,
    )
