# RAG Médico en Español

Microservicio de recuperación de información médica con RAG y un agente de
tool-calling, en español. Expone una API HTTP pensada para que un chatbot o
asistente médico ya existente delegue en ella la búsqueda de información.

Está separado del backend principal a propósito: el ecosistema de RAG y
embeddings vive en Python, y aislar esta capa permite desplegarla y escalarla
sin tocar el servicio que atiende a los usuarios.

```
tu chatbot / backend
       │
       ▼
   HTTP  ──▶  este servicio (FastAPI)
                     │
              ┌──────┴───────┐
              ▼              ▼
     pgvector (Postgres)   Claude Sonnet
     búsqueda coseno       loop de herramientas
     índice HNSW
```

## Qué hace

1. **Ingesta** — parte el contenido médico en chunks respetando los encabezados,
   genera embeddings y los guarda en `pgvector`. Idempotente por fuente.
2. **Retrieval** — búsqueda por distancia coseno con índice HNSW, top-k con
   umbral de distancia para descartar lo irrelevante.
3. **Agente** — loop de tool-calling sobre Claude con tres herramientas
   (`buscar_informacion`, `consultar_historial_paciente`, `agendar_recordatorio`).
   El modelo decide qué usar y cuántas veces; el loop corta a los 6 pasos.
4. **Métricas** — cada consulta se registra con latencia, chunks usados, pasos
   del agente y tokens. `/metricas` devuelve p50 y p95.

## Decisiones técnicas

**pgvector y no Pinecone/Qdrant.** El proyecto ya corre sobre Postgres. pgvector
es una extensión del mismo servidor: cero infraestructura nueva, cero vendor
adicional, los chunks viven junto a los datos de la aplicación y se respaldan con
el mismo `pg_dump`. Un servicio vectorial dedicado se justifica a partir de
millones de vectores o cuando hace falta filtrado por metadatos a gran escala;
no es el caso.

**HNSW y no IVFFlat.** IVFFlat necesita datos representativos para entrenar sus
listas, y aquí el contenido se carga de forma incremental. HNSW se construye
incremental y no degrada con las ingestas nuevas. Cuesta más RAM y escritura más
lenta, irrelevante a este volumen.

**fastembed (ONNX) y no sentence-transformers.** sentence-transformers arrastra
PyTorch, ~2 GB de imagen y un arranque frío muy lento. fastembed corre el mismo
modelo en ONNX sobre CPU y el modelo quantizado pesa ~120 MB. Para una imagen de
contenedor que tiene que arrancar rápido, es la diferencia entre viable y no.

**Embeddings locales y no API.** Costo de API por embedding: cero. En la ingesta
inicial de contenido completo eso es la diferencia entre unos dólares y nada, y
elimina una dependencia externa del camino crítico.

**Modelo multilingüe.** Todo el contenido y todas las consultas son en español.
`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensiones.

**Encabezado dentro del embedding.** Un chunk que dice "Tomar cada 8 horas" no
recupera para "dosis de paracetamol" si pierde su encabezado. Se guarda aparte y
se concatena antes de embeber.

**Umbral de distancia.** Sin umbral, una pregunta fuera de tema recupera los k
chunks menos malos y el modelo responde con ellos como si fueran relevantes. Es
preferible contexto vacío a contexto falso, y en contenido médico no es una
preferencia estética.

## Pruebas

```bash
python -m tests.test_pipeline                      # plomería, sin red ni API
EMBEDDER=fastembed python -m tests.test_pipeline   # + calidad del retrieval
```

La suite corre con `EMBEDDER=hashing`, un embedder determinista sin descargas,
y verifica el schema, el índice, el INSERT de vectores, la búsqueda con `<=>`,
la monotonía del orden, la idempotencia de la ingesta, el loop del agente, el
corte por presupuesto de pasos y la degradación cuando una herramienta falla.

Lo que ese embedder **no** puede verificar es la calidad semántica. Medido: con
hashing, la pregunta "cuánto paracetamol puede tomar un adulto" deja el chunk de
Paracetamol en 3er lugar, y una pregunta fuera de tema puntúa mejor que una en
tema. Es el comportamiento esperado de un hash sin semántica, y por eso las
pruebas de calidad solo corren con el modelo real.

### Resultados de la última corrida

```
embedder=hashing dim=384
[ok] chunking: 7 chunks, encabezados preservados
[ok] ingesta idempotente: 7 chunks tras dos corridas
[ok] búsqueda vectorial: 3.4 ms, 5 resultados, orden monótono
[--] calidad del retrieval: OMITIDA (requiere EMBEDDER=fastembed)
[ok] umbral fuera de tema
[ok] agente: 2 pasos, herramientas=['buscar_informacion'], chunks=5, tokens=200/100
[ok] presupuesto de pasos respetado: cortó en 6
[ok] herramienta caída se degrada a tool_result de error
[ok] contexto vacío es explícito
TODO VERDE
```

Latencia de búsqueda medida sobre 7 chunks: **3–6 ms**. No es un número
representativo: hay que volver a medirlo con el corpus completo.

## Correr local

Con Docker:

```bash
cp .env.example .env        # llenar ANTHROPIC_API_KEY
docker compose up --build
```

Sin Docker, contra un Postgres existente:

```bash
pip install -r requirements.txt
export DATABASE_URL="postgresql://..."
uvicorn app.main:app --reload
```

## Endpoints

| Método | Ruta | Para qué |
|---|---|---|
| GET | `/salud` | Estado, modelo activo, chunks cargados |
| POST | `/ingestar` | Cargar un documento markdown |
| POST | `/buscar` | Retrieval crudo, sin LLM |
| POST | `/consultar` | RAG + agente, respuesta final |
| GET | `/metricas` | p50 / p95 de latencia y tokens |

`/buscar` existe para poder evaluar el retrieval por separado: si el chunk
correcto no aparece ahí, el problema no está en el prompt.

```bash
curl -X POST localhost:8000/ingestar -H 'Content-Type: application/json' \
  -d @- <<'JSON'
{"titulo":"Guía","fuente":"seed/contenido_medico.md","markdown":"# Fiebre\n..."}
JSON

curl -X POST localhost:8000/consultar -H 'Content-Type: application/json' \
  -d '{"pregunta":"¿cuánto paracetamol puedo tomar?","paciente_id":"123"}'
```

## Desplegar en AWS

Lambda con imagen de contenedor. A este volumen entra en la capa gratuita
(1 M de invocaciones y 400 000 GB-segundo al mes). **Cifras estimadas, no
facturadas todavía.**

```bash
aws ecr create-repository --repository-name rag-medico
aws ecr get-login-password | docker login --username AWS --password-stdin "$CUENTA.dkr.ecr.$REGION.amazonaws.com"
docker build -t rag-medico .
docker tag rag-medico "$CUENTA.dkr.ecr.$REGION.amazonaws.com/rag-medico:latest"
docker push "$CUENTA.dkr.ecr.$REGION.amazonaws.com/rag-medico:latest"
```

La imagen usa `uvicorn` como CMD. Para Lambda hay que añadir el AWS Lambda Web
Adapter como extensión y dejar que traduzca el evento a HTTP, o cambiar el CMD
por el Runtime Interface Client. La misma imagen corre sin cambios en Cloud Run,
App Runner, Fargate o cualquier PaaS que acepte contenedores.

`DATABASE_URL` y `ANTHROPIC_API_KEY` van en Secrets Manager, no en variables de
entorno de la función.

## Pendiente

- [ ] Implementar `consultar_historial_paciente` contra tu propia base de pacientes
- [ ] Implementar `agendar_recordatorio` contra tu sistema de recordatorios
- [ ] Calibrar `MAX_DISTANCE` con el corpus real y el modelo real
- [ ] Reemplazar `seed/contenido_medico.md` por contenido revisado por un médico
- [ ] Set de evaluación de retrieval: pares pregunta/chunk esperado, y medir
      recall@5 en cada cambio de modelo o de chunking
- [ ] Caché de embeddings de consultas repetidas

## Aviso

El contenido en `seed/` es de ejemplo y no es material clínico validado. El
servicio orienta, no diagnostica ni prescribe.
