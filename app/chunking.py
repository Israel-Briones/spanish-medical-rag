"""Partido de texto en chunks.

Decisión: partir por encabezado Markdown primero y solo después por tamaño.
Un chunk que cruza dos secciones ("Dosis de paracetamol" + "Contraindicaciones
de ibuprofeno") recupera mal y, en contenido médico, mezclar secciones es
peligroso, no solo impreciso. El encabezado se guarda aparte y se vuelve a
pegar al texto antes de embeber, para que el chunk no pierda su contexto.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ENCABEZADO = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


@dataclass
class Chunk:
    orden: int
    encabezado: str | None
    texto: str

    @property
    def texto_para_embeber(self) -> str:
        """El encabezado entra al embedding; si no, un chunk que dice
        'Tomar cada 8 horas' no recupera para 'dosis de paracetamol'."""
        return f"{self.encabezado}\n\n{self.texto}" if self.encabezado else self.texto


def _secciones(markdown: str) -> list[tuple[str | None, str]]:
    cortes = [(m.start(), m.group(2).strip()) for m in ENCABEZADO.finditer(markdown)]
    if not cortes:
        return [(None, markdown.strip())]

    secciones: list[tuple[str | None, str]] = []
    preambulo = markdown[: cortes[0][0]].strip()
    if preambulo:
        secciones.append((None, preambulo))

    for i, (pos, titulo) in enumerate(cortes):
        fin = cortes[i + 1][0] if i + 1 < len(cortes) else len(markdown)
        cuerpo = markdown[pos:fin]
        cuerpo = ENCABEZADO.sub("", cuerpo, count=1).strip()
        if cuerpo:
            secciones.append((titulo, cuerpo))
    return secciones


def _partir_por_tamano(texto: str, maximo: int, solape: int) -> list[str]:
    """Corta en frontera de párrafo, y si un párrafo solo ya excede el máximo,
    en frontera de oración. Nunca a media palabra."""
    if len(texto) <= maximo:
        return [texto]

    unidades: list[str] = []
    for parrafo in re.split(r"\n\s*\n", texto):
        parrafo = parrafo.strip()
        if not parrafo:
            continue
        if len(parrafo) <= maximo:
            unidades.append(parrafo)
        else:
            unidades.extend(
                o.strip() for o in re.split(r"(?<=[.!?])\s+", parrafo) if o.strip()
            )

    piezas: list[str] = []
    actual = ""
    for u in unidades:
        candidato = f"{actual}\n\n{u}" if actual else u
        if len(candidato) <= maximo or not actual:
            actual = candidato
        else:
            piezas.append(actual)
            # Solape: arrastra la cola del chunk anterior para no cortar una idea
            # justo en la frontera y perderla en los dos lados.
            cola = actual[-solape:] if solape > 0 else ""
            actual = f"{cola}\n\n{u}".strip() if cola else u
    if actual:
        piezas.append(actual)
    return piezas


def partir(markdown: str, maximo: int = 900, solape: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for encabezado, cuerpo in _secciones(markdown):
        for pieza in _partir_por_tamano(cuerpo, maximo, solape):
            chunks.append(Chunk(orden=len(chunks), encabezado=encabezado, texto=pieza))
    return chunks
