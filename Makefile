.PHONY: install test test-real run ingest docker clean

install:
	pip install -r requirements.txt

# Offline, no API spend. This is what should run in CI.
test:
	python -m tests.test_pipeline

# Downloads the model weights on first run (~120 MB).
test-real:
	EMBEDDER=fastembed python -m tests.test_pipeline

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

ingest:
	python -c "import json,pathlib,urllib.request as u; \
d=json.dumps({'title':'Sample medical guide','source':'seed/contenido_medico.md', \
'markdown':pathlib.Path('seed/contenido_medico.md').read_text(encoding='utf-8')}).encode(); \
r=u.Request('http://localhost:8000/ingest',data=d,headers={'Content-Type':'application/json'}); \
print(u.urlopen(r).read().decode())"

docker:
	docker compose up --build

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
