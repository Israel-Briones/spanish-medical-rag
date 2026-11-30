"""Agente con loop de tool-calling sobre Claude.

Esto es lo que separa un agente de una llamada a un LLM: el modelo decide
qué herramienta usar y cuántas veces, y el loop sigue hasta que deja de pedir
herramientas o se agota el presupuesto de pasos.

El cliente se inyecta para poder probar el loop sin gastar API.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .config import settings
from .retrieval import armar_contexto, buscar

log = logging.getLogger(__name__)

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

Usa buscar_informacion antes de responder cualquier pregunta clínica."""

HERRAMIENTAS: list[dict[str, Any]] = [
    {
        "name": "buscar_informacion",
        "description": (
            "Busca en la base de conocimiento médico por similitud "
            "semántica. Úsala siempre antes de responder algo clínico. Puedes llamarla "
            "varias veces con reformulaciones distintas si la primera no trae lo necesario."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "consulta": {
                    "type": "string",
                    "description": "Qué buscar, en lenguaje natural y con términos clínicos si aplica.",
                }
            },
            "required": ["consulta"],
        },
    },
    {
        "name": "consultar_historial_paciente",
        "description": (
            "Devuelve padecimientos crónicos, alergias y medicación activa del paciente. "
            "Úsala cuando la respuesta pueda cambiar por una alergia o una interacción."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"paciente_id": {"type": "string"}},
            "required": ["paciente_id"],
        },
    },
    {
        "name": "agendar_recordatorio",
        "description": (
            "Agenda un recordatorio de seguimiento para el paciente. "
            "Úsala solo si el paciente lo pide o si el seguimiento es parte de la indicación."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "paciente_id": {"type": "string"},
                "mensaje": {"type": "string"},
                "fecha_iso": {"type": "string", "description": "ISO 8601, p. ej. 2026-10-08T09:00:00-06:00"},
            },
            "required": ["paciente_id", "mensaje", "fecha_iso"],
        },
    },
]


class ClienteLLM(Protocol):
    def create(self, **kwargs) -> Any: ...


@dataclass
class Traza:
    """Lo que hizo el agente. Sin esto no se puede depurar ni medir."""
    pasos: int = 0
    herramientas_usadas: list[str] = field(default_factory=list)
    chunks_usados: int = 0
    ms_busqueda: float = 0.0
    tokens_entrada: int = 0
    tokens_salida: int = 0
    citas: list[str] = field(default_factory=list)


def _ejecutar_herramienta(nombre: str, args: dict, traza: Traza) -> str:
    if nombre == "buscar_informacion":
        resultados, ms = buscar(args["consulta"])
        traza.ms_busqueda += ms
        traza.chunks_usados += len(resultados)
        traza.citas.extend(r.cita for r in resultados)
        return armar_contexto(resultados)

    if nombre == "consultar_historial_paciente":
        # Punto de integración con el Postgres de MiMédico. Stub explícito:
        # devolver datos inventados aquí sería peor que devolver vacío.
        return json.dumps(
            {
                "paciente_id": args["paciente_id"],
                "estado": "no_implementado",
                "nota": "Implementar contra tu propia base de pacientes.",
            },
            ensure_ascii=False,
        )

    if nombre == "agendar_recordatorio":
        return json.dumps(
            {
                "estado": "no_implementado",
                "nota": "Implementar contra tu propio sistema de recordatorios.",
                "recibido": args,
            },
            ensure_ascii=False,
        )

    return f"Herramienta desconocida: {nombre}"


def responder(
    pregunta: str,
    cliente: ClienteLLM,
    paciente_id: str | None = None,
    herramientas: list[dict] | None = None,
    ejecutor: Callable[[str, dict, Traza], str] | None = None,
) -> tuple[str, Traza]:
    herramientas = herramientas if herramientas is not None else HERRAMIENTAS
    ejecutor = ejecutor or _ejecutar_herramienta
    traza = Traza()

    contenido_usuario = pregunta
    if paciente_id:
        contenido_usuario = f"[paciente_id: {paciente_id}]\n{pregunta}"
    mensajes: list[dict[str, Any]] = [{"role": "user", "content": contenido_usuario}]

    for _ in range(settings.max_agent_steps):
        traza.pasos += 1
        respuesta = cliente.create(
            model=settings.claude_model,
            max_tokens=1024,
            system=SYSTEM,
            tools=herramientas,
            messages=mensajes,
        )

        uso = getattr(respuesta, "usage", None)
        if uso is not None:
            traza.tokens_entrada += getattr(uso, "input_tokens", 0) or 0
            traza.tokens_salida += getattr(uso, "output_tokens", 0) or 0

        bloques = list(respuesta.content)
        usos = [b for b in bloques if getattr(b, "type", None) == "tool_use"]

        if getattr(respuesta, "stop_reason", None) != "tool_use" or not usos:
            texto = "".join(
                getattr(b, "text", "") for b in bloques if getattr(b, "type", None) == "text"
            )
            return texto.strip(), traza

        mensajes.append({"role": "assistant", "content": bloques})

        resultados_bloque = []
        for u in usos:
            traza.herramientas_usadas.append(u.name)
            try:
                salida = ejecutor(u.name, dict(u.input), traza)
            except Exception as exc:  # una herramienta caída no debe tirar la consulta
                log.exception("herramienta %s falló", u.name)
                salida = f"Error ejecutando {u.name}: {exc}"
                resultados_bloque.append(
                    {"type": "tool_result", "tool_use_id": u.id,
                     "content": salida, "is_error": True}
                )
                continue
            resultados_bloque.append(
                {"type": "tool_result", "tool_use_id": u.id, "content": salida}
            )
        mensajes.append({"role": "user", "content": resultados_bloque})

    return (
        "No pude completar la consulta en los pasos disponibles. "
        "Te recomiendo agendar una consulta con un médico.",
        traza,
    )
