import base64
import io
import os
import random
import time

import requests
import yaml
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from pathlib import Path


def _load_dotenv() -> None:
    """Load KEY=value pairs from a local .env file (next to this file) into
    os.environ without overriding real env vars. The .env file is git-ignored."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_dotenv()


# ----------------------
# CONFIG
# ----------------------

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
GEMINI_TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "300"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "3"))
GEMINI_RETRY_BACKOFF_SEC = float(os.getenv("GEMINI_RETRY_BACKOFF_SEC", "1.5"))


def _load_gemini_api_key() -> str:
    # Preferred: environment variable / local .env file (GEMINI_API_KEY)
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    # Fallback: local config.yaml (git-ignored; copy from config.example.yaml)
    if not os.path.exists(CONFIG_PATH):
        raise RuntimeError(
            f"Config file not found: {CONFIG_PATH}. "
            "Set GEMINI_API_KEY env var, create a local .env, or copy config.example.yaml to config.yaml."
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    api_key = (cfg.get("gemini") or {}).get("API_Key")
    if not api_key or api_key == "CHANGE_ME":
        raise RuntimeError(
            "Gemini API key not found. Set GEMINI_API_KEY env var "
            "or fill gemini.API_Key in your local (git-ignored) config.yaml."
        )

    return api_key


def _load_gemini_model_candidates() -> list[str]:
    models: list[str] = []

    env_models = os.getenv("GEMINI_IMAGE_MODELS")
    if env_models:
        models.extend([m.strip() for m in env_models.split(",") if m.strip()])

    env_model = os.getenv("GEMINI_IMAGE_MODEL")
    if env_model:
        models.append(env_model.strip())

    # Optional config key support
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        gemini_cfg = cfg.get("gemini") or {}
        cfg_model = gemini_cfg.get("model_name")
        if cfg_model:
            models.append(str(cfg_model).strip())

    # Robust fallbacks; code will try these in order until one works.
    models.extend(
        [
            "gemini-3.1-flash-image-preview",
            "gemini-2.0-flash-preview-image-generation",
            "gemini-2.0-flash-exp-image-generation",
            "gemini-1.5-flash",
        ]
    )

    # De-duplicate while preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for m in models:
        if m and m not in seen:
            deduped.append(m)
            seen.add(m)

    return deduped


GEMINI_API_KEY = _load_gemini_api_key()
GEMINI_MODELS = _load_gemini_model_candidates()

app = FastAPI()
print(f"Gemini image backend ready (models={GEMINI_MODELS})")


# ----------------------
# MODELS
# ----------------------

class InferRequest(BaseModel):
    mode: str              # txt2img | img2img2
    prompt: str
    negative_prompt: str | None = None
    image1: str | None = None
    image2: str | None = None
    steps: int = 8
    guidance_scale: float = 1.0
    width: int = 1024
    height: int = 1024


# ----------------------
# HELPERS
# ----------------------

def b64_to_img(b64: str) -> Image.Image:
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").resize((1024, 1024))


def img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _extract_image_b64_from_gemini(data: dict) -> str | None:
    for candidate in data.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                return inline["data"]
    return None


def _is_square_image_b64(image_b64: str) -> bool:
    try:
        img = Image.open(io.BytesIO(base64.b64decode(image_b64)))
        return img.width == img.height
    except Exception:
        return False


def _is_retryable_status(status_code: int) -> bool:
    return status_code in {429, 500, 502, 503, 504}


def generate_with_gemini(prompt: str, image: Image.Image | None = None) -> str:
    # Keep request schema compatibility with prior FLUX settings by folding
    # non-native controls into natural-language instructions when needed.
    parts: list[dict] = [{"text": prompt}]

    if image is not None:
        img_b64 = img_to_b64(image)
        parts.insert(
            0,
            {
                "inlineData": {
                    "mimeType": "image/png",
                    "data": img_b64,
                }
            },
        )

    payload = {
        "contents": [{"parts": parts}],
        # Request both text+image so image parts are returned when available.
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"]
        },
    }

    last_error = "Unknown Gemini error"
    for model in GEMINI_MODELS:
        gemini_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        max_attempts = max(1, GEMINI_MAX_RETRIES + 1)
        for attempt in range(1, max_attempts + 1):
            try:
                r = requests.post(
                    gemini_url,
                    params={"key": GEMINI_API_KEY},
                    json=payload,
                    timeout=GEMINI_TIMEOUT,
                )
            except requests.exceptions.RequestException as e:
                last_error = f"Could not reach Gemini API for model '{model}' (attempt {attempt}/{max_attempts}): {e}"
                if attempt < max_attempts:
                    sleep_s = GEMINI_RETRY_BACKOFF_SEC * (2 ** (attempt - 1))
                    print(f"Gemini retry: model={model} attempt={attempt}/{max_attempts} reason=network_error sleep={sleep_s:.1f}s")
                    time.sleep(sleep_s)
                    continue
                break

            if r.status_code == 404:
                last_error = f"Model '{model}' not available: {r.text[:300]}"
                break

            if r.status_code != 200:
                if _is_retryable_status(r.status_code) and attempt < max_attempts:
                    sleep_s = GEMINI_RETRY_BACKOFF_SEC * (2 ** (attempt - 1))
                    print(
                        f"Gemini retry: model={model} attempt={attempt}/{max_attempts} "
                        f"reason=http_{r.status_code} sleep={sleep_s:.1f}s"
                    )
                    time.sleep(sleep_s)
                    continue
                if _is_retryable_status(r.status_code):
                    last_error = f"Gemini HTTP {r.status_code}: {r.text[:500]}"
                    break
                raise HTTPException(status_code=502, detail=f"Gemini HTTP {r.status_code}: {r.text[:500]}")

            try:
                data = r.json()
            except Exception:
                if attempt < max_attempts:
                    sleep_s = GEMINI_RETRY_BACKOFF_SEC * (2 ** (attempt - 1))
                    print(f"Gemini retry: model={model} attempt={attempt}/{max_attempts} reason=non_json sleep={sleep_s:.1f}s")
                    time.sleep(sleep_s)
                    continue
                raise HTTPException(status_code=502, detail=f"Gemini returned non-JSON: {r.text[:500]}")

            image_b64 = _extract_image_b64_from_gemini(data)
            if image_b64:
                if not _is_square_image_b64(image_b64):
                    last_error = "Model returned non-square image while 1:1 is required"
                    if attempt < max_attempts:
                        sleep_s = GEMINI_RETRY_BACKOFF_SEC * (2 ** (attempt - 1))
                        print(f"Gemini retry: model={model} attempt={attempt}/{max_attempts} reason=non_square sleep={sleep_s:.1f}s")
                        time.sleep(sleep_s)
                        continue
                    break
                return image_b64

            last_error = f"Model '{model}' returned no image data: {str(data)[:300]}"
            if attempt < max_attempts:
                sleep_s = GEMINI_RETRY_BACKOFF_SEC * (2 ** (attempt - 1))
                print(f"Gemini retry: model={model} attempt={attempt}/{max_attempts} reason=no_image sleep={sleep_s:.1f}s")
                time.sleep(sleep_s)
                continue
            break

    raise HTTPException(status_code=502, detail=f"Gemini image generation failed after model fallbacks. Last error: {last_error}")


# ----------------------
# ROUTES
# ----------------------

@app.get("/")
def root():
    return {"status": "Nano-Banana2 API running", "endpoints": ["/infer"], "models": GEMINI_MODELS}


@app.post("/infer")
def infer(req: InferRequest):
    # Preserve response contract: include a numeric seed field.
    seed = random.randint(0, 2**32 - 1)

    target_side = req.width if req.width == req.height else 1024
    size_hint = (
        f" Generate a strict square 1:1 image only at {target_side}x{target_side}."
        " Do not generate rectangular output."
    )
    quality_hint = (
        f" Keep quality high; intended inference steps={req.steps}, guidance_scale={req.guidance_scale}."
    )
    neg_hint = f" Avoid: {req.negative_prompt}." if req.negative_prompt else ""

    enriched_prompt = req.prompt + size_hint + quality_hint + neg_hint

    if req.mode == "txt2img":
        image_b64 = generate_with_gemini(enriched_prompt, image=None)

    elif req.mode == "img2img2":
        if not req.image1 or not req.image2:
            raise HTTPException(status_code=400, detail="image1 and image2 are required for 'img2img2'")

        img1 = b64_to_img(req.image1)
        img2 = b64_to_img(req.image2)
        blended = Image.blend(img1, img2, 0.5)
        image_b64 = generate_with_gemini(enriched_prompt, image=blended)

    else:
        return {"error": f"Unknown mode '{req.mode}'. Use 'txt2img' or 'img2img2'"}

    return {
        "seed": seed,
        "image": image_b64,
    }


# ----------------------
# ENTRY POINT
# ----------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8113)