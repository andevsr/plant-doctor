# 🪴 Plant Doctor — real-time plant diagnosis with Gemma 4 on Cerebras

Point your webcam at a houseplant and get an instant, multi-agent health diagnosis —
identification, visible symptoms, likely cause, and a concrete fix — narrated out loud.
Built to showcase how **Cerebras Inference** makes a multi-agent vision pipeline feel
*real-time*, with a side-by-side comparison against a simulated conventional GPU.

---

## What it does

When you click **Analyze frame**, the app captures one webcam frame and runs a
**multi-agent pipeline** on **Gemma 4 (31B, multimodal)** via Cerebras:

1. **Three specialist agents run in parallel** (`asyncio.gather`), each a separate Gemma 4 vision call on the same frame:
   - **Identifier** — names the plant species / closest type.
   - **SymptomScanner** — reports only *visible* problems (yellowing, spots, wilting, pests, mold…).
   - **DiagnosisGuide** — receives the frame **plus a reference chart** (`reference.jpg`, a symptom → cause → fix guide) and matches symptoms to the most likely cause + one care action.
2. **A coordinator agent** (text-only Gemma 4 call) takes the three opinions, resolves disagreements, and produces the final diagnosis and a one-sentence spoken recommendation.
3. The UI shows each agent's verdict (with per-agent latency), a big **decision banner**, and **speaks** the recommendation aloud via the Web Speech API.

### The centerpiece: speed comparison
Each result is shown in two panels driven by the same data:
- **Cerebras (live)** — rendered the instant the response returns.
- **GPU baseline (simulated)** — the *same* result throttled to ~100 tokens/sec (~2–3s/decision), clearly labeled **simulated**, so the audience can *see* how much faster Cerebras is.

### Robustness
- **Per-agent fault isolation + timeouts** — a failed or slow agent shows "agent error" in its card; the rest of the pipeline keeps going.
- **No-webcam fallback** — if the camera is unavailable, it loops over sample images in `static/samples/`.
- **One request per click** — no constant polling; the app makes a single API call on demand.

---

## Tech stack

- **Backend:** Python + FastAPI (async). Serves the frontend same-origin via `StaticFiles` (no CORS).
- **Model:** Gemma 4 31B (multimodal) on **Cerebras Inference**, accessed through the OpenAI-compatible API (`openai` SDK's `AsyncOpenAI`).
- **Frontend:** one static vanilla HTML/JS file — webcam capture, canvas downscaling, Web Speech narration. No framework.
- All model calls use `temperature=0` and `reasoning_effort="none"` for low latency; vision requests send the image as a base64 data URI (image before text); structured output via JSON mode.

---

## Project layout

```
server.py              FastAPI app: startup model discovery, /health, /samples, /analyze
app/
  config.py            Loads CEREBRAS_API_KEY / base URL (.env supported)
  llm.py               Cerebras client, model discovery, agents + coordinator pipeline
static/
  index.html           The entire frontend (vanilla JS)
  samples/             Drop-in images for the no-webcam fallback
scripts/
  discover_model.py    Lists Cerebras models and resolves the Gemma 4 id
test_call.py           One-shot vision smoke test (prints response + latency)
reference.jpg          Symptom → cause → fix chart fed to the DiagnosisGuide agent
```

---

## Setup & run

**Requirements:** Python 3.13+, a Cerebras API key (`csk-...`).

1. **Install dependencies** (either tool works):
   ```bash
   uv sync                      # recommended
   # or:  pip install -r requirements.txt
   ```

2. **Add your API key** — create a `.env` file (it is gitignored):
   ```
   CEREBRAS_API_KEY=csk-your-key-here
   ```

3. **(Optional) Verify connectivity** — resolve the model id and run a vision smoke test:
   ```bash
   uv run python scripts/discover_model.py
   uv run python test_call.py
   ```

4. **Start the server:**
   ```bash
   uv run uvicorn server:app --reload --port 8000
   ```
   The startup log prints the resolved Gemma 4 model id and confirms the reference chart loaded.

5. **Open** http://localhost:8000/ , allow camera access, point at a plant, and click **Analyze frame** (or press **Space**).

> The model id is **discovered at runtime** from `GET /v1/models` (never hardcoded). To pin it explicitly, set `GEMMA_MODEL_ID` in your environment.

---

## Endpoints

| Method | Path        | Purpose                                                        |
|--------|-------------|---------------------------------------------------------------|
| GET    | `/`         | The frontend (served from `static/`)                          |
| GET    | `/health`   | `{status, model_id}`                                          |
| GET    | `/samples`  | Lists images in `static/samples/` for the no-webcam fallback  |
| POST   | `/analyze`  | Body `{frame}` (JPEG data URI) → `{agents, final, total_ms}`  |

---

## Why Cerebras

The demo's value proposition *is* speed: running **four sequential-and-parallel LLM calls**
(three vision specialists + a coordinator) per frame is only pleasant when inference is fast.
The live-vs-simulated panels make that difference visible at a glance.
