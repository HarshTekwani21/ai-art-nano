# AI ART Nano

A kids-friendly, 3-word art generator. Pick a **Subject → Verb → Object**
(only combinations listed in `combinations.csv` are allowed), pick an art
style, an LLM writes a child-safe image prompt sentence, and Google Gemini
("Nano Banana") renders the square image.

## Architecture

```
index.html ──► main2.py (:8991) ──► LLM endpoint ──► sentence
                    │                                  │
                    │  /word/step1..4, /styles, /health│
                    └──► main.py (:8113 /infer) ──► Gemini image models
                    └──► outputs/{style}_{subject}_{verb}_{object}_{ts}.png
```

| File | Role |
|---|---|
| `main2.py` | Orchestrator + UI server: word selection, LLM sentence, prompt building (anatomy + safety suffixes), calls image backend |
| `main.py` | Gemini image backend (`/infer`, model fallbacks + retries) |
| `index.html` | Single-file frontend (4-step wizard) |
| `combinations.csv` | 28,532 allowed Subject/Verb/Object triples (28 subjects, 27 verbs, 48 objects) |
| `word_trie.py` | Legacy standalone word API — superseded by `main2.py`, kept for reference |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate        # Windows; `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
```

### Secrets (never commit)

Real keys are **not** in this repo. Provide them one of two ways:

**Option A — local config file** (git-ignored):
```powershell
Copy-Item config.example.yaml config.yaml   # then fill in your keys
```

**Option B — environment / `.env`** (git-ignored, real env vars win):
```powershell
Copy-Item .env.example .env                  # then fill in your keys
# …or set them directly, e.g. PowerShell:
$env:GEMINI_API_KEY = "…"
$env:LLM_API_KEY    = "…"
```

> ⚠️ Keys that previously lived in a plaintext `config.yaml` should be
> treated as exposed everywhere that file was shared — rotate them.

## Run

Two terminals, both from this folder:

```powershell
# Terminal 1 — Gemini image backend (:8113)
python main.py

# Terminal 2 — orchestrator + UI (:8991)
python main2.py --serve --port 8991
```

Open http://localhost:8991/ — the UI must be served by `main2.py`
(opening `index.html` via `file://` will not work).

## Key endpoints

- `GET  /` — UI (`index.html`)
- `GET  /health`, `GET /styles`
- `GET  /word/step1` · `POST /word/step2` · `POST /word/step3` · `POST /word/step4`
- `POST /art/generate` — `{style, word1, word2, word3, count?, save_to_disk?}`
- `POST /infer` (main.py) — `{mode: "txt2img"|"img2img2", prompt, …}` → `{seed, image}`
