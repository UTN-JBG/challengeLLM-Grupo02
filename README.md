# 🏆 Agent-Based Financial QA Challenge (UTN FRSR)

Repositorio oficial del **Desafío Competitivo Integrador** de la materia electiva **Desarrollo de Aplicaciones con LLMs y Modelos Generativos** (Universidad Tecnológica Nacional · Facultad Regional San Rafael).

---

## 🎯 Misión del Desafío

Construir un sistema de **Agent-Based Financial QA** expuesto como microservicio HTTP (`POST /solve`) capaz de responder consultas cuantitativas sobre reportes financieros híbridos (**Formularios 10-K / TAT-QA**), combinando tablas contables y notas narrativas, delegando el cálculo exacto a herramientas deterministas y absteniéndose (`ABSTAIN`) cuando falte evidencia indispensable.

---

## 📦 Estructura y Contenido del Kit Inicial

```text
aieng-utn-rag-challenge/
├── data/
│   └── dev_set.json                   # Dataset Público de Desarrollo (150 casos)
├── docs/
│   ├── assets/                        # Capturas reales de la plataforma y el visualizador
│   ├── GUIA_DIDACTICA.md              # Guía de buenas prácticas, tools, RAG y referencia
│   ├── guia_didactica.html            # Presentación interactiva con notas de estudio
│   ├── guia_plataforma.html           # Manual paso a paso de la Plataforma Cloud (con capturas)
│   └── guia_viewer.html               # Manual paso a paso del Visualizador local (con capturas)
├── notebooks/
│   └── Colab_Starter_Template.ipynb   # Plantilla para Google Colab + cloudflared
├── scripts/
│   ├── run_local_eval.py              # Cliente HTTP para evaluación local
│   ├── start_tunnel.py                # Túnel Cloudflare hacia localhost (CLI y Colab)
│   ├── viewer.py                      # Visualizador web de casos y predicciones
│   └── viewer_ui/                     # Interfaz web estática (HTML/CSS/JS)
├── src/
│   ├── __init__.py
│   ├── schemas.py                     # Contrato formal Pydantic v2
│   ├── evaluator.py                   # Arnés de evaluación local offline
│   └── server.py                      # Plantilla base FastAPI (GET /health, POST /solve)
├── AGENTS.md                          # Guía operativa para desarrolladores y agentes
├── ARCHITECTURE.md                    # Mapa técnico y flujo de evaluación local/remota
├── README.md
└── requirements.txt
```

* **`src/schemas.py`**: Contrato formal Pydantic v2 (`CaseInput`, `CaseOutput`, `ExecutionStep`, `TokenUsage`).
* **`src/evaluator.py`**: Arnés de evaluación local offline (idéntico al motor del servidor central).
* **`src/server.py`**: Plantilla base del microservicio FastAPI (`GET /health` y `POST /solve`).
* **`scripts/run_local_eval.py`**: Cliente HTTP que envía `data/dev_set.json` a tu `POST /solve` local y ejecuta `src/evaluator.py`.
* **`scripts/start_tunnel.py`**: CLI recomendado (Terminal 3) para exponer tu servidor local vía Cloudflare Tunnel verificando `GET /health` previo (alternativas: `cloudflared` manual o dominio HTTPS propio); además exporta `start_tunnel()` reutilizado en Colab.
* **`scripts/viewer.py`**: Visualizador web local para recorrer los 150 casos de `data/dev_set.json` y contrastar `predictions_local.json` contra el *Ground Truth*.
* **`data/dev_set.json`**: Dataset Público de Desarrollo (**150 casos**: 135 resolubles `SOLVED` + 15 incompletos `ABSTAIN`).
* **`notebooks/Colab_Starter_Template.ipynb`**: Plantilla en 6 celdas para el **Track Open-Weight** en Google Colab GPU T4: clona/actualiza el **repositorio propio de tu equipo** (`REPO_URL`, público o privado con `GITHUB_TOKEN`), define `sync_repo()` y descarga `cloudflared` (Celda 1), instala `llama-cpp-python` con CUDA 12 (Celda 2), descarga el modelo GGUF y exporta `LOCAL_MODEL_PATH` (Celda 3), hace `pull`, fija `RUNTIME_ENV=colab` y levanta `src/server.py` en hilo daemon (Celda 4), ejecuta la evaluación local configurable (Celda 5) y abre/renueva el túnel vía `scripts/start_tunnel.py` (Celda 6).

---

## 🚀 Inicio Rápido

```bash
# 1. Clonar (o hacer fork hacia el repo propio de tu equipo) e instalar dependencias
git clone https://github.com/chebaperez/aieng-utn-rag-challenge.git
cd aieng-utn-rag-challenge
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Levantar el servidor de caja negra (Terminal 1)
uvicorn src.server:app --host 0.0.0.0 --port 8000

# 3. Evaluar tu servidor HTTP localmente contra data/dev_set.json (Terminal 2)
python scripts/run_local_eval.py --limit 20 --verbose

# 4. Explorar visualmente los 150 casos y contrastar predicciones vs Ground Truth
python scripts/viewer.py --open

# 5. Exponer el servidor al Evaluador Remoto vía Cloudflare Tunnel (Terminal 3, recomendado)
python scripts/start_tunnel.py
# Alternativas: `cloudflared tunnel --url http://127.0.0.1:8000` manual o un dominio HTTPS propio.
```

> **💡 Flujo de trabajo en Track Open-Weight (Colab):** cada equipo debe trabajar sobre **su propio repositorio en GitHub** (fork o copia del Starter Kit, público/accesible por HTTPS para Colab). **En Colab no se desarrolla**: desarrollá en tu PC local, hacé `push` a la rama principal de tu repositorio y usá `notebooks/Colab_Starter_Template.ipynb` únicamente para clonar/hacer `pull` y ejecutar en GPU T4.

---

## 🔌 Ejemplo del Contrato JSON (`POST /solve`)

### Entrada (`CaseInput`)
```json
{
  "case_id": "dev_001",
  "question": "What was the percentage change in total emissions?",
  "table": [
    ["", "2019", "2018"],
    ["Total emissions", "4,785.7", "5,087.6"]
  ],
  "paragraphs": [
    {"index": 1, "text": "Greenhouse gas emissions (Tonnes of CO2e)."}
  ]
}
```

### Salida (`CaseOutput`)
```json
{
  "case_id": "dev_001",
  "verdict": "SOLVED",
  "primary_value": -5.934,
  "scale": "percent",
  "derivation": "(4785.7 - 5087.6) / 5087.6 * 100",
  "execution_trace": [
    {
      "step_index": 1,
      "tool_name": "safe_calculate",
      "tool_input": {"expression": "(4785.7 - 5087.6) / 5087.6 * 100"},
      "tool_output": "-5.934036"
    }
  ],
  "usage": {
    "prompt_tokens": 350,
    "completion_tokens": 80,
    "total_tokens": 430,
    "llm_calls": 1
  }
}
```

---

## ⚖️ Reglas de Evaluación y Puntuación

1. **Contrato Estricto (`CaseOutput`):**
   - `verdict`: `"SOLVED"` o `"ABSTAIN"`.
   - `primary_value`: `float` finito obligatorio si `verdict == "SOLVED"`; `null` si `verdict == "ABSTAIN"`.
   - `scale`: `null`, `"thousand"`, `"million"`, `"billion"` o `"percent"`. Cuando `scale == "percent"`, el valor debe expresarse en puntos porcentuales de 0 a 100 (ej. `15.4` para `15.4%`, nunca `0.154`).
   - `execution_trace`: Al menos 1 paso de herramienta registrado cuando `verdict == "SOLVED"`.
   - `usage`: `total_tokens` debe ser exactamente igual a `prompt_tokens + completion_tokens`.
2. **Normalización y Tolerancia:**
   - Las magnitudes (`thousand`, `million`, `billion`, `null`) se normalizan al marco de escala del *Ground Truth* y se aprueban si `abs_err <= 0.01` o `rel_err <= 0.001`.
   - `"percent"` solo es compatible con `"percent"`.
3. **Función de Puntuación Asimétrica:**
   - **`+1.0` punto:** `SOLVED` correcto dentro de tolerancia.
   - **` 0.0` puntos:** `ABSTAIN` declarado o `TIMEOUT` (`>90s` en el endpoint).
   - **`-1.0` punto:** `SOLVED` erróneo, escala incompatible o alucinación sobre un caso `ABSTAIN`.
   - **`-1.5` puntos:** Violación del esquema `CaseOutput` o error HTTP 5xx/conexión.
4. **Criterio de Desempate en Leaderboard:**
   1. Mayor Puntaje Neto acumulado.
   2. Menor consumo total de tokens (`total_tokens`).
   3. Menor latencia promedio por caso.

---

## 🤖 Implementación del Agente (Nivel 3)

El stub de `src/server.py` fue reemplazado por un pipeline modular **sin tocar** los
invariantes (`src/schemas.py`, `src/evaluator.py`, `data/dev_set.json`, ni las rutas de
`GET /health` y `POST /solve`):

| Módulo | Responsabilidad |
| :--- | :--- |
| `src/tools.py` | Herramientas **deterministas**: `inspect_table` (alineación de columnas), `search_notes` (recuperación léxica), `safe_calculate` (aritmética vía **AST**, sin `eval()`), `detect_scale_hint` (escala advisory), `verify_operands_grounded_in_evidence` (anti-alucinación) y `detect_missing_years` (señal de columnas amputadas). |
| `src/llm.py` | Cliente LLM único con 3 backends: `openai_compat` (Ollama local / APIs), `llama_cpp` (runtime Colab T4) y `script` (doble para tests). |
| `src/telemetry.py` | Acumulador de `usage` por caso: garantiza `total == prompt + completion` y `llm_calls` real. |
| `src/prompts.py` | Prompts de los tres nodos (Analista / Investigador / Auditor), con salida JSON estricta. |
| `src/agent.py` | Orquestación, arbitraje, guardrails de grounding/escala/porcentaje y presupuesto de tiempo por caso. |
| `src/server.py` | Sólo capa HTTP: valida con `CaseOutput.model_validate`, serializa casos con un lock y nunca devuelve 5xx. |

**Flujo (Nivel 3):** contexto con *Retrieval Adaptativo* → **Analista** (1-shot) →
guardrail de grounding (1 reintento con feedback) → **Investigador** independiente con
herramientas → **arbitraje** → **Auditor** (grounding, orden temporal `Reciente - Base`,
coherencia escala/%) → guardrails finales (`* 100` en percent, `safe_calculate`) → `CaseOutput`.

**Niveles (`AGENT_LEVEL`, default `3`):**

| Nivel | Nodos LLM/caso | Para qué sirve |
| :--- | :---: | :--- |
| `1` | 1 | Extracción 1-shot + guardrails: mínima latencia, referencia de costo. |
| `2` | 2 | + Investigador independiente y arbitraje (segunda opinión). |
| `3` | 3 | + Auditor. Recomendado en **Colab GPU T4**; en CPU local supera el presupuesto. |

```bash
cp .env.example .env            # y ajustar LLM_MODEL / LLM_PROVIDER según el entorno
python scripts/probe_case.py --case dev_001 --level 1 --show-trace   # sondeo 1 caso
python scripts/probe_case.py --limit 3 --level 1                     # sondeo rápido
python -m unittest discover -s tests                                  # 42 tests (contrato + tools)
```

> **💡 En CPU local un caso de Nivel 1 tarda ~40 s** (medido con `qwen2.5:3b-instruct`);
> el Nivel 3 necesita ~3 llamadas, por lo que **las corridas de 150 casos se hacen en
> Colab GPU T4** (donde cada llamada cuesta 1–3 s) siguiendo el ciclo
> `Host local -> GitHub -> Colab` de `AGENTS.md §3.1`.

---

## 📚 Documentación Complementaria

* [**Presentación Interactiva (`docs/guia_didactica.html`)**](./docs/guia_didactica.html): Versión web interactiva (abrir en el navegador) con diagramas clicables, simuladores de escala/puntaje y panel sincronizado de notas de estudio (`N`).
* [**Guía del Visualizador Local (`docs/guia_viewer.html`)**](./docs/guia_viewer.html): Manual paso a paso con capturas reales de `scripts/viewer.py` para explorar `data/dev_set.json`, cargar `predictions_local.json`, filtrar errores (`WRONG_VALUE`, `SCALE_MISMATCH`, `HALLUCINATION_ON_ABSTAIN`, `ABSTAIN_CAUTIOUS`, `SCHEMA_ERROR`) y auditar `Execution Trace` y telemetría.
* [**Guía de la Plataforma de Evaluación Cloud (`docs/guia_plataforma.html`)**](./docs/guia_plataforma.html): Manual paso a paso con capturas reales desde el registro del equipo y generación de la `API Key`, hasta las corridas de Calibración (30 casos), el Diagnóstico Ciego, la recuperación ante caídas de túnel (`Reanudar`) y la Evaluación Final (100 casos).
* [**Guía Didáctica y de Buenas Prácticas (`docs/GUIA_DIDACTICA.md`)**](./docs/GUIA_DIDACTICA.md): Catálogo conceptual de tools recomendadas, estrategia efectiva de RAG (*Retrieval Adaptativo* vs. *Pattern RAG*), progresión didáctica de referencia en 3 niveles con resultados medidos, patrones de falla y uso del Evaluador Remoto.
* [**Arquitectura del Starter Kit (`ARCHITECTURE.md`)**](./ARCHITECTURE.md): Mapa de componentes, contrato HTTP de caja negra, flujo de evaluación local/remota y topologías por Track.
* [**Guía Operativa para Agentes y Desarrolladores (`AGENTS.md`)**](./AGENTS.md): Invariantes del contrato, flujo de verificación offline y checklist de diagnóstico.

