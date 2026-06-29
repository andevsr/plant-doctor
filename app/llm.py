import asyncio
import json
import os
import time

from openai import AsyncOpenAI

from app.config import CEREBRAS_BASE_URL, require_api_key

RECYCLE_PROMPT = (
    "You are a recycling classifier. Identify the single main object in the image "
    "and what material it is made of. Respond ONLY with a JSON object using exactly "
    'these keys: "label" (short name including material, e.g. "plastic water bottle"), '
    '"assessment" (one short sentence on whether and how it can be recycled), '
    '"confidence" (a number between 0 and 1). Return only the JSON object.'
)


def get_client() -> AsyncOpenAI:
    """Build an AsyncOpenAI client pointed at Cerebras Inference."""
    return AsyncOpenAI(api_key=require_api_key(), base_url=CEREBRAS_BASE_URL)


async def list_model_ids() -> list[str]:
    """Return all model ids exposed by the Cerebras account."""
    client = get_client()
    resp = await client.models.list()
    return sorted(m.id for m in resp.data)


def pick_gemma4(ids: list[str]) -> list[str]:
    """Return the gemma-4 candidate id(s) from a list of model ids."""
    return [i for i in ids if "gemma" in i.lower() and "4" in i.lower()]


async def resolve_model_id() -> str:
    """Resolve the Gemma 4 model id.

    Honors a GEMMA_MODEL_ID env override; otherwise discovers it from the
    Cerebras /v1/models endpoint. Fails loudly if the id is ambiguous so we
    never silently guess.
    """
    override = os.environ.get("GEMMA_MODEL_ID")
    if override:
        return override

    ids = await list_model_ids()
    candidates = pick_gemma4(ids)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise RuntimeError(
            f"No gemma-4 model found on this account. Available models: {ids}. "
            "Set GEMMA_MODEL_ID explicitly."
        )
    raise RuntimeError(
        f"Multiple gemma-4 candidates: {candidates}. "
        "Set GEMMA_MODEL_ID to the exact one you want."
    )


def _as_data_uri(frame: str) -> str:
    """Accept either a full data URI or bare base64 and normalize to a data URI."""
    if frame.startswith("data:"):
        return frame
    return f"data:image/jpeg;base64,{frame}"


async def classify_recyclable(client: AsyncOpenAI, model_id: str, frame: str) -> dict:
    """Run one Gemma 4 vision agent that classifies the object as recyclable material.

    Returns a dict with keys: label, assessment, confidence.
    """
    data_uri = _as_data_uri(frame)
    resp = await client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": [
                    # Image BEFORE text, per Cerebras/Gemma vision convention.
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": RECYCLE_PROMPT},
                ],
            }
        ],
        temperature=0,
        response_format={"type": "json_object"},
        extra_body={"reasoning_effort": "none"},
    )
    return json.loads(resp.choices[0].message.content)


# ---------------------------------------------------------------------------
# Plant-care multi-agent pipeline
# ---------------------------------------------------------------------------

SPECIALISTS = [
    (
        "Identifier",
        "You see one houseplant on a webcam. Identify the species or closest type (e.g. pothos, "
        "snake plant, monstera, succulent, fern). If it isn't a plant, say so. Reply ONLY JSON: "
        '{"label": species or "not a plant", "assessment": one sentence on what you see, '
        '"confidence": 0-1, "flag": true if you cannot identify it}',
    ),
    (
        "SymptomScanner",
        "You inspect a houseplant for visible problems only: leaf yellowing, brown/crispy edges, "
        "spots, wilting, mushy stem, leggy growth, webbing or visible pests, mold/white powder. "
        "Report what you actually SEE, not guesses about cause. Reply ONLY JSON: "
        '{"label": primary symptom or "healthy", "assessment": all symptoms in one sentence, '
        '"confidence": 0-1, "flag": true if a symptom looks severe or spreading}',
    ),
    (
        "DiagnosisGuide",  # this is the agent that also gets reference.jpg
        "You get the plant frame AND a reference chart of common houseplant problems "
        "(symptom -> cause -> fix). Match the visible symptoms to the chart and give the single most "
        "likely cause plus one concrete care action. Reply ONLY JSON: "
        '{"label": likely cause (e.g. overwatering, low humidity, pest, nutrient deficiency), '
        '"assessment": the recommended fix in one sentence, "confidence": 0-1, '
        '"flag": true if action is urgent}',
    ),
]

AGENT_TIMEOUT_S = 20.0  # per Gemma call; a hung/slow agent fails fast instead of stalling

coord_sys = (
    "You are a plant-care coordinator. Given three agent opinions (plant ID, observed "
    "symptoms, likely cause + fix), output a final diagnosis and what the user should do, resolving "
    'any disagreement. Reply ONLY JSON: {"decision": short diagnosis, "narration": one friendly '
    'spoken sentence with the problem and the single most important action, "confidence": 0-1, '
    '"notes": any caveat}. Respond in JSON.'
)


async def _run_specialist(
    client: AsyncOpenAI, model_id: str, name: str, prompt: str, image_uris: list[str]
) -> dict:
    """Run one specialist vision call. Returns its JSON plus name + latency_ms.

    Errors are caught so a single failing agent never aborts the whole pipeline.
    """
    content = [{"type": "image_url", "image_url": {"url": u}} for u in image_uris]
    content.append({"type": "text", "text": prompt})
    start = time.perf_counter()
    try:
        resp = await client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": content}],
            temperature=0,
            response_format={"type": "json_object"},
            extra_body={"reasoning_effort": "none"},
            timeout=AGENT_TIMEOUT_S,
        )
        data = json.loads(resp.choices[0].message.content)
    except Exception as e:  # noqa: BLE001 - keep pipeline alive
        data = {"label": "agent error", "assessment": str(e), "confidence": 0, "flag": True}
    latency_ms = round((time.perf_counter() - start) * 1000)
    return {"name": name, "latency_ms": latency_ms, **data}


async def _run_coordinator(
    client: AsyncOpenAI, model_id: str, agents: list[dict]
) -> tuple[dict, int]:
    """Text-only coordinator that resolves the three opinions into a final decision."""
    opinions = [
        {k: a.get(k) for k in ("name", "label", "assessment", "confidence", "flag")}
        for a in agents
    ]
    user_msg = "Here are the three agent opinions as JSON:\n" + json.dumps(opinions)
    start = time.perf_counter()
    try:
        resp = await client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": coord_sys},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
            response_format={"type": "json_object"},
            extra_body={"reasoning_effort": "none"},
            timeout=AGENT_TIMEOUT_S,
        )
        final = json.loads(resp.choices[0].message.content)
    except Exception as e:  # noqa: BLE001
        final = {"decision": "error", "narration": str(e), "confidence": 0, "notes": ""}
    latency_ms = round((time.perf_counter() - start) * 1000)
    return final, latency_ms


async def run_pipeline(
    client: AsyncOpenAI, model_id: str, frame: str, reference_uri: str
) -> dict:
    """Run the three specialists in parallel, then the coordinator. Times the whole thing."""
    frame_uri = _as_data_uri(frame)
    overall_start = time.perf_counter()

    tasks = []
    for name, prompt in SPECIALISTS:
        images = [frame_uri, reference_uri] if name == "DiagnosisGuide" else [frame_uri]
        tasks.append(_run_specialist(client, model_id, name, prompt, images))
    agents = await asyncio.gather(*tasks)

    final, coord_ms = await _run_coordinator(client, model_id, agents)
    final["latency_ms"] = coord_ms

    total_ms = round((time.perf_counter() - overall_start) * 1000)
    return {"agents": agents, "final": final, "total_ms": total_ms}
