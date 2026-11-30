"""Prueba de punta a punta: chunking -> pgvector -> retrieval -> loop del agente.

Corre sin red y sin gastar API:
  EMBEDDER=hashing   -> no descarga pesos
  ClienteFalso       -> emula la respuesta de Claude, incluido tool_use

Lo que sí es real aquí: el schema, el índice HNSW, el INSERT de vectores,
la búsqueda con `<=>` y el loop de tool-calling completo.

Lo que NO se puede probar con EMBEDDER=hashing es la CALIDAD del retrieval.
Medido: con hashing, la pregunta "cuánto paracetamol puede tomar un adulto"
deja el chunk de Paracetamol en 3er lugar (dist 0.9464) detrás de Fiebre
(0.9305), y una pregunta fuera de tema puntúa mejor (0.7841) que una en tema.
Es el comportamiento esperado de un hash sin semántica. Por eso las pruebas de
calidad solo corren con EMBEDDER=fastembed.

Uso:  python -m tests.test_pipeline                  # plomería, sin red
      EMBEDDER=fastembed python -m tests.test_pipeline   # + calidad, descarga pesos
"""
from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("EMBEDDER", "hashing")
if os.environ["EMBEDDER"] == "hashing":
    # El hash produce distancias ~0.78–0.97 para todo. Con el umbral de producción
    # (0.75) no sobreviviría ningún resultado y no se podría probar la plomería.
    os.environ.setdefault("MAX_DISTANCE", "2.0")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app import db                                  # noqa: E402
from app.agent import HERRAMIENTAS, responder       # noqa: E402
from app.chunking import partir                     # noqa: E402
from app.config import settings                     # noqa: E402
from app.ingest import ingestar                     # noqa: E402
from app.retrieval import armar_contexto, buscar    # noqa: E402

SEED = pathlib.Path(__file__).resolve().parents[1] / "seed" / "contenido_medico.md"


# --- doble de prueba del cliente de Claude -------------------------------------

class Bloque:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Uso:
    def __init__(self, i, o):
        self.input_tokens, self.output_tokens = i, o


class Respuesta:
    def __init__(self, content, stop_reason, uso=(100, 50)):
        self.content = content
        self.stop_reason = stop_reason
        self.usage = Uso(*uso)


class ClienteFalso:
    """Primer turno pide la herramienta; segundo turno responde con el contexto."""

    def __init__(self, consulta="dosis de paracetamol en adultos"):
        self.consulta = consulta
        self.llamadas = 0
        self.contexto_recibido = ""

    def create(self, **kw):
        self.llamadas += 1
        if self.llamadas == 1:
            return Respuesta(
                [Bloque(type="tool_use", id="tu_1", name="buscar_informacion",
                        input={"consulta": self.consulta})],
                stop_reason="tool_use",
            )
        ultimo = kw["messages"][-1]["content"]
        self.contexto_recibido = str(ultimo[0]["content"])
        return Respuesta(
            [Bloque(type="text", text="De 500 a 1000 mg cada 6 a 8 horas, "
                                      "máximo 4 g al día [1].")],
            stop_reason="end_turn",
        )


# --- pruebas -------------------------------------------------------------------

def test_chunking_respeta_encabezados():
    chunks = partir(SEED.read_text(encoding="utf-8"), settings.chunk_chars,
                    settings.chunk_overlap)
    assert chunks, "no generó chunks"
    assert all(len(c.texto) <= settings.chunk_chars * 1.6 for c in chunks), \
        "hay chunks desproporcionados"
    encabezados = {c.encabezado for c in chunks if c.encabezado}
    assert "Paracetamol" in encabezados and "Ibuprofeno" in encabezados
    uno = next(c for c in chunks if c.encabezado == "Paracetamol")
    assert uno.texto_para_embeber.startswith("Paracetamol"), \
        "el encabezado debe entrar al texto que se embebe"
    return chunks


def test_ingesta_es_idempotente():
    md = SEED.read_text(encoding="utf-8")
    a = ingestar("Guía médica de ejemplo", "seed/contenido_medico.md", md)
    b = ingestar("Guía médica de ejemplo", "seed/contenido_medico.md", md)
    assert a["chunks"] == b["chunks"], "reingestar cambió el conteo"
    with db.conexion() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM rag.chunks")
        total = cur.fetchone()[0]
    assert total == a["chunks"], f"ingesta duplicada: {total} != {a['chunks']}"
    return a["chunks"]


def test_busqueda_vectorial_funciona():
    """Plomería del retrieval: devuelve resultados, respeta top_k y ordena
    monótonamente por distancia. No dice nada sobre la calidad semántica."""
    resultados, ms = buscar("cuánto paracetamol puede tomar un adulto al día")
    assert resultados, "no recuperó nada (¿MAX_DISTANCE muy bajo para este embedder?)"
    assert len(resultados) <= settings.top_k, "ignoró top_k"
    distancias = [r.distancia for r in resultados]
    assert distancias == sorted(distancias), f"orden incorrecto: {distancias}"
    assert all(0.0 <= d <= 2.0 for d in distancias), "distancia coseno fuera de rango"
    return resultados, ms


def test_calidad_del_retrieval():
    """Solo con el modelo real. Con hashing esto falla por diseño."""
    if settings.embedder != "fastembed":
        return None
    casos = [
        ("cuánto paracetamol puede tomar un adulto al día", "Paracetamol"),
        ("me duele la cabeza de un solo lado y me molesta la luz", "Dolor de cabeza"),
        ("qué tomo si tengo gastritis", "Ibuprofeno"),
        ("mi presión salió en 185 sobre 120", "Hipertensión"),
    ]
    fallos = []
    for pregunta, esperado in casos:
        resultados, _ = buscar(pregunta)
        citas = [r.cita for r in resultados]
        if not any(esperado in c for c in citas):
            fallos.append((pregunta, esperado, citas))
    assert not fallos, f"el chunk esperado no apareció en top-{settings.top_k}: {fallos}"
    return len(casos)


def test_umbral_descarta_lo_irrelevante():
    resultados, _ = buscar("cómo configurar un router de fibra óptica")
    assert len(resultados) <= settings.top_k
    if settings.embedder == "fastembed":
        assert not resultados, \
            f"una pregunta fuera de tema pasó el umbral: {[r.cita for r in resultados]}"
    return [r.cita for r in resultados]


def test_loop_del_agente():
    cliente = ClienteFalso()
    texto, traza = responder("¿Cuánto paracetamol puedo tomar?", cliente)
    assert cliente.llamadas == 2, f"el loop dio {cliente.llamadas} vueltas, esperaba 2"
    assert traza.herramientas_usadas == ["buscar_informacion"]
    assert traza.chunks_usados > 0, "el agente no recibió contexto"
    assert "Paracetamol" in cliente.contexto_recibido, \
        "el contexto inyectado no contiene la sección correcta"
    assert traza.tokens_entrada == 200 and traza.tokens_salida == 100, \
        "no acumuló tokens de los dos turnos"
    assert texto
    return texto, traza


def test_agente_corta_en_bucle_infinito():
    class Terco:
        llamadas = 0

        def create(self, **kw):
            self.llamadas += 1
            return Respuesta(
                [Bloque(type="tool_use", id=f"tu_{self.llamadas}",
                        name="buscar_informacion", input={"consulta": "x"})],
                stop_reason="tool_use",
            )

    terco = Terco()
    texto, traza = responder("loop", terco)
    assert traza.pasos == settings.max_agent_steps, \
        f"no respetó el presupuesto: {traza.pasos}"
    assert "no pude completar" in texto.lower()
    return traza.pasos


def test_herramienta_caida_no_tira_la_consulta():
    def ejecutor_roto(nombre, args, traza):
        raise RuntimeError("Postgres se cayó")

    cliente = ClienteFalso()
    texto, traza = responder("x", cliente, herramientas=HERRAMIENTAS,
                             ejecutor=ejecutor_roto)
    assert texto, "la excepción burbujeó en vez de volverse tool_result de error"
    return texto


def test_contexto_vacio_es_explicito():
    assert "sin resultados" in armar_contexto([])


if __name__ == "__main__":
    db.inicializar(settings.embedding_dim)
    db.verificar_dimension(settings.embedding_dim)

    print(f"embedder={settings.embedder} dim={settings.embedding_dim}\n")

    chunks = test_chunking_respeta_encabezados()
    print(f"[ok] chunking: {len(chunks)} chunks, encabezados preservados")

    n = test_ingesta_es_idempotente()
    print(f"[ok] ingesta idempotente: {n} chunks tras dos corridas")

    resultados, ms = test_busqueda_vectorial_funciona()
    print(f"[ok] búsqueda vectorial: {ms:.1f} ms, {len(resultados)} resultados, "
          f"orden monótono")
    for r in resultados:
        print(f"        {r.distancia:.4f}  {r.cita}")

    n_casos = test_calidad_del_retrieval()
    if n_casos is None:
        print("[--] calidad del retrieval: OMITIDA (requiere EMBEDDER=fastembed)")
    else:
        print(f"[ok] calidad del retrieval: {n_casos}/{n_casos} casos con el modelo real")

    citas = test_umbral_descarta_lo_irrelevante()
    print(f"[ok] umbral fuera de tema: {len(citas)} resultados sobrevivieron")

    texto, traza = test_loop_del_agente()
    print(f"[ok] agente: {traza.pasos} pasos, herramientas={traza.herramientas_usadas}, "
          f"chunks={traza.chunks_usados}, tokens={traza.tokens_entrada}/{traza.tokens_salida}")
    print(f"        respuesta: {texto}")

    pasos = test_agente_corta_en_bucle_infinito()
    print(f"[ok] presupuesto de pasos respetado: cortó en {pasos}")

    test_herramienta_caida_no_tira_la_consulta()
    print("[ok] herramienta caída se degrada a tool_result de error")

    test_contexto_vacio_es_explicito()
    print("[ok] contexto vacío es explícito\n")
    print("TODO VERDE")
