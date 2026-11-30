.PHONY: instalar pruebas pruebas-reales correr ingestar docker limpiar

instalar:
	pip install -r requirements.txt

# Sin red, sin API. Es lo que debería correr en CI.
pruebas:
	python -m tests.test_pipeline

# Descarga los pesos del modelo la primera vez (~120 MB).
pruebas-reales:
	EMBEDDER=fastembed python -m tests.test_pipeline

correr:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

ingestar:
	python -c "import json,pathlib,urllib.request as u; \
d=json.dumps({'titulo':'Guía médica de ejemplo','fuente':'seed/contenido_medico.md', \
'markdown':pathlib.Path('seed/contenido_medico.md').read_text(encoding='utf-8')}).encode(); \
r=u.Request('http://localhost:8000/ingestar',data=d,headers={'Content-Type':'application/json'}); \
print(u.urlopen(r).read().decode())"

docker:
	docker compose up --build

limpiar:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
