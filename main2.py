"""
AI_ART/main.py

Unified backend that exposes:
1) Word-trie style endpoints (CSV-based progressive selection)
2) Art-generation endpoint that calls image backend endpoint at /infer
3) LLM sentence generation (OpenAI-compatible endpoint) — always ON
   The backend automatically crafts a vivid sentence from the three words
   before sending to the image backend; no client flag needed.

Run this file + Flux_9B/main.py, then use this API only.
"""

import base64
import csv
import os
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import requests
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

IMAGE_API = "http://localhost:8113/infer"
MAX_STEP_CHOICES = 8

app = FastAPI(
    title="AI ART Backend",
    description="Word selection + LLM sentence crafting + image generation in one backend",
    version="5.0.0",
)

@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(Path(__file__).parent / "index.html")

# Allow all origins for local development — tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# DOTENV — load local .env (git-ignored) without overriding real env vars
# ─────────────────────────────────────────────────────────────────────────────

def _load_dotenv() -> None:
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

# ─────────────────────────────────────────────────────────────────────────────
# LLM CONFIG — set via environment variables; always active, no client toggle
# ─────────────────────────────────────────────────────────────────────────────

def _load_llm_config_from_file() -> dict:
    cfg_path = Path(__file__).resolve().parent / "config.yaml"
    if not cfg_path.exists():
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("llm") or {}


_llm_file_cfg = _load_llm_config_from_file()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", _llm_file_cfg.get("base_url", "http://localhost:1234/v1"))
LLM_API_KEY = os.getenv("LLM_API_KEY", _llm_file_cfg.get("api_key", ""))
if LLM_API_KEY == "CHANGE_ME":  # placeholder from config.example.yaml — treat as unset
    LLM_API_KEY = ""
LLM_MODEL = os.getenv("LLM_MODEL", _llm_file_cfg.get("model_name", "gemma-3-1b-it"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", str(_llm_file_cfg.get("temperature", 0.8))))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", str(_llm_file_cfg.get("max_tokens", 120))))
LLM_VERIFY_SSL = os.getenv(
    "LLM_VERIFY_SSL",
    str(_llm_file_cfg.get("verify_ssl", True)).lower(),
).lower() in {"1", "true", "yes", "on"}

LLM_SYSTEM_PROMPT_TEMPLATE = (
    "You are a creative prompt engineer specialising in AI image generation. "
    "Given three words — a subject, a verb, and an object — you must write a single, "
    "vivid, image-generation-ready sentence that naturally incorporates all three. "
    "The image will be rendered in the art style: {style_name}. "
    "Write the sentence so that its mood, tone, and visual language fit that style. "
    "Rules:\n"
    "- Use all three words (subject, verb, object) naturally in the sentence.\n"
    "- The sentence must clearly depict a visual scene suitable for an AI image model.\n"
    "- The wording should evoke the aesthetic of '{style_name}' — e.g. for Anime use dynamic "
    "  energy and vivid expression; for Oil Painting use dramatic, painterly language; "
    "  for Pixel Art use crisp, retro descriptions; for Watercolor use soft, flowing imagery, etc.\n"
    "- Keep it concise: one sentence, 20–50 words.\n"
    "- Do NOT include quotation marks, bullet points, or any explanation.\n"
    "- Output ONLY the sentence, nothing else."
    "- Don't Humanize any Animals"
    "- Don't Create Female Characters out of Animals"
)

# ─────────────────────────────────────────────────────────────────────────────
# SAFETY SUFFIX
# ─────────────────────────────────────────────────────────────────────────────
SAFETY_SUFFIX = (
    ", perfectly structured and visually coherent scene, "
    "realistic and physically plausible anatomy and geometry, "
    "strict anatomical correctness for each subject type, "
    "accurate skeletal structure and joint placement, "
    "correct number of limbs for the species, "
    "exactly two arms and two legs for human subjects, "
    "exactly five fingers on each hand, one head per body, "
    "no extra limbs, no extra fingers, no extra heads, "
    "no duplicated body parts, no cloned faces, "
    "no missing limbs, no fused limbs, no merged fingers, "
    "no twisted joints, no broken wrists, no malformed hands, "
    "symmetrical facial features, aligned eyes, natural expressions, "
    "stable posture and balanced body proportions, "
    "clean and readable silhouette, "
    "no distorted geometry, no stretched body parts, "
    "no warped perspective errors, no unnatural bending, "
    "clear separation between characters, "
    "proper depth and spatial consistency, "
    "no blur artifacts, no glitch effects, "
    "no text, no letters, no numbers, no symbols, "
    "no watermark, no logo, no signature, no caption, "
    "family-friendly safe content only, "
    "the image contains absolutely zero written text."
)

# ─────────────────────────────────────────────────────────────────────────────
# ART STYLES
# ─────────────────────────────────────────────────────────────────────────────
ART_STYLES = {
    "realistic": {
        "name": "Realistic",
        "prompt": (
            "A highly realistic and immersive scene showing {subject} actively '{verb}' in relation to {obj}. "
            "The environment is believable and logically constructed, with authentic materials and natural proportions. "
            "Fine surface details such as skin texture, fabric fibers, reflections, and subtle imperfections are clearly visible. "
            "Soft natural lighting creates depth with gentle shadows and realistic highlights. "
            "The subject is sharply in focus while the background fades slightly with cinematic depth of field. "
            "The overall mood feels grounded, cinematic, and true to life."
        ),
    },
    "anime-style": {
    "name": "Anime Style",
    "prompt": (
        "A beautifully illustrated anime-style scene featuring {subject} dynamically '{verb}' in relation to {obj}. "
        "The scene uses clean line art and smooth cel shading with vibrant colors and cinematic lighting. "
        "All subjects are depicted with anatomically accurate, non-human characteristics, preserving their natural form and behavior. "
        "No human-like expressions, poses, or features are present in animals or non-human entities. "
        "The composition uses dramatic perspective and subtle motion elements to emphasize energy and realism within a stylized anime aesthetic. "
        "The background enhances the natural environment and narrative atmosphere without introducing anthropomorphic elements."
        )
    },
    "cartoonish": {
    "name": "Cartoonish",
    "prompt": (
        "A playful cartoon-style scene of {subject} energetically '{verb}' in relation to {obj}. "
        "The design features simplified shapes, bold outlines, and stylized proportions while maintaining natural, non-human characteristics. "
        "Animals or non-human entities are depicted with anatomically appropriate features and realistic behavior, without human-like expressions, gestures, or emotions. "
        "Bright, cheerful colors and smooth shading create a lively and engaging tone. "
        "The environment is simplified but clearly supports the action, keeping the focus on the main subject. "
        "The overall feeling is fun, dynamic, and visually appealing without anthropomorphic elements."
        )
    },
    "oil-painting": {
        "name": "Oil Painting",
        "prompt": (
            "A classical oil painting portraying {subject} dramatically '{verb}' in relation to {obj}. "
            "Rich layered brushstrokes and textured paint create depth and emotion. "
            "The lighting follows a dramatic chiaroscuro style with strong contrast between light and shadow. "
            "Colors are deep and luminous, blending naturally across the canvas surface. "
            "The composition feels timeless and museum-worthy, with a powerful emotional presence."
        ),
    },
    "watercolor": {
        "name": "Watercolor",
        "prompt": (
            "A delicate watercolor illustration of {subject} gently '{verb}' in relation to {obj}. "
            "Soft translucent washes blend organically across textured paper. "
            "Edges flow naturally with subtle pigment diffusion, creating an airy and graceful atmosphere. "
            "Light pastel tones enhance the emotional softness of the scene. "
            "The composition feels poetic, calm, and artistically expressive."
        ),
    },
    "pixel-art": {
        "name": "Pixel Art",
        "prompt": (
            "A detailed retro pixel art scene showing {subject} clearly '{verb}' in relation to {obj}. "
            "The design uses crisp pixel edges and a limited but vibrant color palette. "
            "Foreground and background layers are clearly separated to maintain readability. "
            "Shading is done using classic pixel techniques to create depth while preserving the retro aesthetic. "
            "The overall style feels nostalgic, like a polished 32-bit era video game."
        ),
    },
    "sketch": {
        "name": "Sketch",
        "prompt": (
            "A refined hand-drawn sketch of {subject} thoughtfully '{verb}' in relation to {obj}. "
            "The artwork features expressive pencil strokes with visible line variation and shading. "
            "Cross-hatching and tonal gradients add depth and realism. "
            "The composition emphasizes form, gesture, and emotional nuance rather than color. "
            "The result feels raw, artistic, and authentic like a professional sketchbook drawing."
        ),
    },
    "clay-animation": {
        "name": "Clay Animation",
        "prompt": (
            "A charming clay animation scene featuring {subject} physically '{verb}' in relation to {obj}. "
            "The characters appear hand-sculpted with soft rounded forms and visible clay texture. "
            "Subtle imperfections and fingerprints enhance the handcrafted feel. "
            "Warm studio lighting casts gentle shadows across a miniature diorama-style environment. "
            "The scene feels playful, tactile, and reminiscent of stop-motion animated films."
        ),
    },
    "storybook": {
        "name": "StoryBook",
        "prompt": (
            "A heartwarming storybook illustration showing {subject} gently '{verb}' in relation to {obj}. "
            "The environment is richly detailed and magical yet comforting, enhancing the narrative quality. "
            "Soft painterly textures and warm glowing light create a cozy atmosphere. "
            "Characters are expressive and emotionally engaging, with natural interaction within the scene. "
            "The composition feels like a beautifully illustrated children's book page, full of charm and storytelling depth."
        ),
    },
    "fantasy": {
        "name": "Fantasy",
        "prompt": (
            "A grand fantasy scene featuring {subject} magically '{verb}' in relation to {obj}. "
            "The environment feels otherworldly yet richly detailed, filled with towering ancient structures, "
            "glowing runes, floating particles of light, and mystical natural elements. "
            "Soft ethereal illumination mixes with dramatic highlights, creating depth and wonder. "
            "The atmosphere carries a sense of epic scale and enchanted realism, "
            "with subtle magical energy radiating around the subject. "
            "The composition feels cinematic, immersive, and inspired by high-fantasy worlds. "
            "{structure}"
        ),
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# SUBJECT STRUCTURE (anatomy-aware prompt constraints)
# ─────────────────────────────────────────────────────────────────────────────
SUBJECT_STRUCTURE_SENTENCES: Dict[str, str] = {
    "Spiderman":       "Spiderman must have exactly 1 head, 2 eyes, 2 arms, 2 hands with 5 fingers each, and 2 legs; he is wearing his red-and-blue spider suit and mask, with no extra limbs or duplicate body parts.",
    "Santaclaus":      "Santa Claus must have exactly 1 head, 2 eyes, 2 arms, 2 hands with 5 fingers each, and 2 legs; he is wearing the classic red suit, belt, and boots, with no extra limbs or extra faces.",
    "Shrek":           "Shrek is a humanoid ogre with exactly 1 head, 2 eyes, 2 arms, 2 hands with 5 fingers each, and 2 legs; no duplicated faces, extra fingers, or extra limbs.",
    "Winnie-The-Pooh": "Winnie-The-Pooh is an anthropomorphic bear with exactly 1 head, 2 eyes, 2 arms, 2 hands, and 2 legs; no extra body parts.",
    "Building":        "Building is a non-living object and should not have any biological anatomy like eyes, arms, legs, or faces.",
    "Candle":          "Candle is a non-living object and should not have any biological anatomy like eyes, arms, legs, or faces.",
}

QUADRUPED_SUBJECTS = {"Bear","Cat","Dog","Elephant","Lion","Mouse","Panda","Pig","Tiger","Unicorn","Turtle","Crocodile"}
BIRD_SUBJECTS      = {"Bird","Chicken","Penguin"}
HUMANOID_SUBJECTS  = {"Santaclaus","Spiderman","Shrek","Winnie-The-Pooh","Teacher","Man","Woman","Boy","Girl","Child","Baby","People","Family","Dancers"}


def _subject_structure_clause(subject: str) -> str:
    if subject in SUBJECT_STRUCTURE_SENTENCES:
        return SUBJECT_STRUCTURE_SENTENCES[subject]
    if subject in HUMANOID_SUBJECTS:
        return (f"{subject} must have exactly 1 head, 2 eyes, 2 arms, 2 hands with 5 fingers each, and 2 legs, "
                "with normal human body proportions and absolutely no extra or missing body parts.")
    if subject in QUADRUPED_SUBJECTS:
        return (f"{subject} is a four-legged creature with exactly 1 head, 2 eyes, 4 legs, natural paws/feet, and a species-appropriate tail, "
                "with no human hands and no extra limbs or duplicate faces.")
    if subject in BIRD_SUBJECTS:
        return (f"{subject} must have exactly 1 head, 2 eyes, 2 wings, and 2 legs, with bird-like anatomy and no extra limbs or human hands.")
    if subject in {"Dolphin", "Shark"}:
        return (f"{subject} is aquatic with exactly 1 head, 2 eyes, fins, and a tail; no legs, no hands, and no extra body parts.")
    if subject == "Ants":
        return "Ants are insects with exactly 1 head, 2 eyes, 6 legs, and 2 antennae, with no extra body parts."
    return (f"{subject} must keep strict, physically correct anatomy for its species: exactly one head, aligned eyes, correct limb count, "
            "and no extra limbs, fingers, faces, or missing body parts.")


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(style: str, subject: str, verb: str, obj: str) -> str:
    template = ART_STYLES[style]["prompt"]
    structure_clause = _subject_structure_clause(subject)
    base = template.format(subject=subject, verb=verb, obj=obj, structure=structure_clause)
    if "{structure}" not in template:
        base = base + " " + structure_clause
    return base + SAFETY_SUFFIX


def _style_visual_suffix(style: str) -> str:
    """
    Extract the purely visual/atmospheric lines from a style template —
    everything except the first sentence that references {subject}/{verb}/{obj}.
    These lines describe rendering technique, lighting, mood, and medium,
    which we append after the LLM sentence to steer the image model toward that style.
    """
    template = ART_STYLES[style]["prompt"]
    # Split into sentences, drop any that contain a placeholder
    sentences = [s.strip() for s in template.replace("\n", " ").split(". ") if s.strip()]
    visual_lines = [
        s for s in sentences
        if "{subject}" not in s and "{verb}" not in s
        and "{obj}" not in s and "{structure}" not in s
    ]
    return ". ".join(visual_lines).strip(" .")


def build_prompt_from_sentence(sentence: str, subject: str, style: str) -> str:
    """
    Combine:
      1. LLM-crafted scene sentence  (what happens, written in the style's voice)
      2. Style visual suffix          (how it looks — medium, lighting, rendering)
      3. Subject anatomy clause       (anatomy correctness)
      4. Safety suffix                (global quality + safety steers)
    """
    structure_clause = _subject_structure_clause(subject)
    style_visual     = _style_visual_suffix(style)
    return f"{sentence} {style_visual}. {structure_clause}{SAFETY_SUFFIX}"


def save_image(b64: str, name: str = "result.png", output_dir: str = "outputs") -> str:
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, name)
    with open(file_path, "wb") as f:
        f.write(base64.b64decode(b64))
    print(f"  Saved  : {file_path}")
    return file_path


# ─────────────────────────────────────────────────────────────────────────────
# LLM — always called internally, never toggled by the client
# ─────────────────────────────────────────────────────────────────────────────

def call_llm_for_sentence(subject: str, verb: str, obj: str, style: str) -> str:
    """
    Internal helper. Calls the configured OpenAI-compatible endpoint
    and returns a single vivid, image-ready sentence written in the
    aesthetic voice of the chosen art style.
    Raises HTTPException on failure.
    """
    url        = LLM_BASE_URL.rstrip("/") + "/chat/completions"
    style_name = ART_STYLES[style]["name"]

    # Build a style-aware system prompt
    system_prompt = LLM_SYSTEM_PROMPT_TEMPLATE.format(style_name=style_name)

    # user_message = (
    #     f'Art style: {style_name}\n'
    #     f'Subject: "{subject}"\n'
    #     f'Verb: "{verb}"\n'
    #     f'Object: "{obj}"\n\n'
    #     f"Write one vivid, image-generation-ready sentence in the aesthetic of {style_name} "
    #     "that uses all three words naturally. Output ONLY the sentence."
    # )
    user_message = (
    f'Art style: {style_name}\n'
    f'Subject: "{subject}"\n'
    f'Action: "{verb}"\n'
    f'Object: "{obj}"\n\n'
     "Write ONE single, vivid, child-friendly image-generation sentence in the aesthetic of "
    f"{style_name}.\n"
    f'The main subject MUST remain exactly "{subject}" and must not be replaced or changed.\n'
    f'The object MUST remain exactly "{obj}" and must not be replaced with a different animal or character.\n'
    "If the action implies harm (such as eating, biting, attacking, hunting, chasing, or harming), "
    "the object must be transformed into a clearly inanimate version of itself (for example: a toy, cake, cookie, balloon, costume, drawing, or plush version of the object).\n"
    "The scene must not show any real animal harming another real animal.\n"
    "No violence, no predatory behavior, no fear, no injury, no aggression.\n"
    "The subject must have correct natural anatomy (no extra limbs, no duplicate tails, no extra fins, no mutations, proper body proportions).\n"
    "Ensure a clean silhouette and realistic limb count appropriate for the species.\n"
    "The tone must be joyful, colorful, soft, and appropriate for young children.\n"

    "Output ONLY the sentence."
)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLM_API_KEY}",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "temperature": LLM_TEMPERATURE,
        "max_tokens":  LLM_MAX_TOKENS,
    }

    print(f"\n  LLM call → {url}  model={LLM_MODEL}  style={style_name}")
    print(f"  Words   : subject={subject!r}  verb={verb!r}  object={obj!r}")

    try:
        r = requests.post(url, json=payload, headers=headers, timeout=60, verify=LLM_VERIFY_SSL)
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Could not reach LLM endpoint: {e}")

    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"LLM returned HTTP {r.status_code}: {r.text[:400]}")

    try:
        data = r.json()
    except Exception:
        raise HTTPException(status_code=502, detail=f"LLM returned non-JSON: {r.text[:400]}")

    try:
        sentence = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as e:
        raise HTTPException(status_code=502, detail=f"Unexpected LLM response shape: {e} — {data}")

    if not sentence:
        raise HTTPException(status_code=502, detail="LLM returned an empty sentence.")

    print(f"  LLM sentence: {sentence}")
    return sentence


# ─────────────────────────────────────────────────────────────────────────────
# WORD TRIE
# ─────────────────────────────────────────────────────────────────────────────

class WordCombinations:
    def __init__(self, csv_filepath: str):
        self.csv_filepath = csv_filepath
        self.list1: List[str] = []
        self.list2: List[str] = []
        self.list3: List[str] = []
        self.allowed_combinations: Dict[tuple, Set[str]] = defaultdict(set)
        self.word1_to_word2: Dict[str, Set[str]] = defaultdict(set)
        self.load_from_csv()

    def load_from_csv(self):
        if not os.path.exists(self.csv_filepath):
            return
        with open(self.csv_filepath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                return
            fieldnames = reader.fieldnames or list(rows[0].keys())
            if len(fieldnames) < 3:
                return
            col1, col2, col3 = fieldnames[0], fieldnames[1], fieldnames[2]
            s1, s2, s3 = set(), set(), set()
            for row in rows:
                w1 = row.get(col1, "").strip()
                w2 = row.get(col2, "").strip()
                w3 = row.get(col3, "").strip()
                if not (w1 and w2 and w3):
                    continue
                s1.add(w1); s2.add(w2); s3.add(w3)
                self.allowed_combinations[(w1, w2)].add(w3)
                self.word1_to_word2[w1].add(w2)
            self.list1 = sorted(s1)
            self.list2 = sorted(s2)
            self.list3 = sorted(s3)

    def get_available_list2_words(self, word1: str) -> List[str]:
        if word1 not in self.list1:
            raise ValueError(f"Word '{word1}' not found in subjects")
        return sorted(self.word1_to_word2.get(word1, set()))

    def get_available_list3_words(self, word1: str, word2: str) -> List[str]:
        if word1 not in self.list1:
            raise ValueError(f"'{word1}' not in subjects")
        if word2 not in self.list2:
            raise ValueError(f"'{word2}' not in verbs")
        return sorted(self.allowed_combinations.get((word1, word2), set()))

    def is_valid_combination(self, w1: str, w2: str, w3: str) -> bool:
        return w3 in self.allowed_combinations.get((w1, w2), set())

    def get_stats(self) -> Dict:
        total = sum(len(v) for v in self.allowed_combinations.values())
        return {
            "total_subjects": len(self.list1),
            "total_verbs": len(self.list2),
            "total_objects": len(self.list3),
            "total_allowed_combinations": total,
            "unique_subject_verb_pairs": len(self.allowed_combinations),
        }


def _resolve_csv_path() -> str:
    here = Path(__file__).resolve().parent
    local_csv = here / "combinations.csv"
    root_csv  = here.parent / "combinations.csv"
    return str(local_csv) if local_csv.exists() else str(root_csv)


word_combinations = WordCombinations(_resolve_csv_path())


class WordSelectionClient:
    def get_subjects(self) -> List[str]:
        return word_combinations.list1

    def step1(self, count: int = 8) -> List[str]:
        """Get random subjects. If count is -1, return all subjects."""
        subjects = word_combinations.list1
        if not subjects:
            raise ValueError("No subjects available. Check combinations.csv")
        if count == -1:
            return subjects
        n = min(count, len(subjects))
        return random.sample(subjects, n)

    def step2(self, word1: str, count: int = 8) -> List[str]:
        """Get random verbs for the given subject. If count is -1, return all."""
        available = word_combinations.get_available_list2_words(word1)
        if count == -1:
            return sorted(available)
        n = min(count, len(available))
        return sorted(random.sample(available, n))

    def step3(self, word1: str, word2: str, count: int = 8) -> List[str]:
        """Get random objects for the given subject and verb. If count is -1, return all."""
        available = word_combinations.get_available_list3_words(word1, word2)
        if count == -1:
            return sorted(available)
        n = min(count, len(available))
        return sorted(random.sample(available, n))

    def is_valid(self, w1: str, w2: str, w3: str) -> bool:
        return word_combinations.is_valid_combination(w1, w2, w3)

    def pick_random_combo(self) -> tuple[str, str, str]:
        subjects = self.get_subjects()
        if not subjects:
            raise ValueError("No subjects available. Check combinations.csv")
        subject = random.choice(subjects)
        verbs = word_combinations.get_available_list2_words(subject)
        if not verbs:
            raise ValueError(f"No verbs available for subject '{subject}'")
        verb = random.choice(verbs)
        objects = word_combinations.get_available_list3_words(subject, verb)
        if not objects:
            raise ValueError(f"No objects available for ({subject}, {verb})")
        obj = random.choice(objects)
        if not self.is_valid(subject, verb, obj):
            raise ValueError("Generated invalid combination")
        return subject, verb, obj


# ─────────────────────────────────────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────────────────────────────────────

class Step1Request(BaseModel):
    word1: str
    count: int = Field(default=8)

class Step2Request(BaseModel):
    word1: str
    word2: str
    count: int = Field(default=8)

class FinalSelectionRequest(BaseModel):
    word1: str
    word2: str
    word3: str

class GenerateArtRequest(BaseModel):
    style: str = Field(default="realistic")
    count: int = Field(default=1, ge=1, le=20)
    word1: Optional[str] = None
    word2: Optional[str] = None
    word3: Optional[str] = None
    save_to_disk: bool = True
    # NOTE: use_llm_sentence is NOT exposed to the client.
    # The backend ALWAYS uses the LLM to craft the sentence.


# ─────────────────────────────────────────────────────────────────────────────f
# CORE GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def _generate_from_specific_words(
    style: str,
    word1: str,
    word2: str,
    word3: str,
    save_to_disk: bool,
):
    """
    1. Call LLM to craft a vivid sentence from (word1, word2, word3).
    2. Build full image prompt from that sentence.
    3. Call image backend and return result dict.
    """
    if style not in ART_STYLES:
        raise HTTPException(status_code=400, detail=f"Unknown style '{style}'")
    if not word_combinations.is_valid_combination(word1, word2, word3):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid combination: ({word1}, {word2}, {word3}) not found in CSV",
        )

    # ── Step 1: LLM sentence — style-aware (always) ───────────────────────
    llm_sentence = call_llm_for_sentence(word1, word2, word3, style)

    # ── Step 2: Build image prompt — LLM sentence + style visuals + anatomy + safety
    prompt = build_prompt_from_sentence(llm_sentence, word1, style)

    # ── Step 3: Call image backend ────────────────────────────────────────
    payload = {
        "mode": "txt2img",
        "prompt": prompt,
        "steps": 4,
        "guidance_scale": 1.0,
        "width": 1024,
        "height": 1024,
    }

    try:
        r = requests.post(IMAGE_API, json=payload, timeout=300)
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Could not reach image API: {e}")

    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Image API HTTP {r.status_code}: {r.text[:300]}")

    try:
        result = r.json()
    except Exception:
        raise HTTPException(status_code=502, detail=f"Image API returned non-JSON: {r.text[:300]}")

    if "image" not in result:
        raise HTTPException(status_code=502, detail=result.get("error", "Unknown image API error"))

    saved_file = None
    if save_to_disk:
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"{style}_{word1}_{word2}_{word3}_{ts}.png".replace(" ", "_")
        saved_file = save_image(result["image"], fname)

    return {
        "style":        style,
        "subject":      word1,
        "verb":         word2,
        "object":       word3,
        "llm_sentence": llm_sentence,
        "prompt":       prompt,
        "seed":         result.get("seed"),
        "image":        result["image"],
        "saved_file":   saved_file,
    }


# ─────────────────────────────────────────────────────────────────────────────
# API ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "name": "AI ART Backend",
        "version": "5.0.0",
        "status": "running",
        "image_endpoint": IMAGE_API,
        "llm": {"base_url": LLM_BASE_URL, "model": LLM_MODEL, "api_key_set": bool(LLM_API_KEY)},
        "note": "LLM sentence generation is always active; no client flag needed.",
        "endpoints": {
            "word": ["/word/list1", "/word/step1", "/word/step2", "/word/step3", "/word/step4"],
            "art":  ["/art/generate", "/styles", "/health"],
        },
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "csv_loaded": bool(word_combinations.list1),
        "stats": word_combinations.get_stats() if word_combinations.list1 else {},
        "llm": {"base_url": LLM_BASE_URL, "model": LLM_MODEL, "api_key_set": bool(LLM_API_KEY)},
    }


@app.get("/styles")
def styles():
    return {
        "count": len(ART_STYLES),
        "styles": [{"key": k, "name": v["name"]} for k, v in ART_STYLES.items()],
    }


# ── Word endpoints ────────────────────────────────────────────────────────────

@app.get("/word/list1")
def get_list1():
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    return {"count": len(word_combinations.list1), "words": word_combinations.list1}


@app.get(
    "/word/step1",
    summary="Step 1: Return random subjects from the list",
    description=(
        "Picks unique subjects at random from the complete list1 (subjects) pool. "
        "Useful for seeding the frontend word-selection UI with fresh options on each load or refresh. "
        "Use count=-1 to return all subjects."
    ),
)
def step1(count: int = 8):
    """
    GET /word/step1 — returns randomly sampled subjects from list1.
    
    Query parameter:
    - count: Number of random subjects to return (default 8, use -1 for all)
    """
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    wsc = WordSelectionClient()
    sampled = wsc.step1(count=count)
    print(sampled,count)
    return {
        "step": 1,
        "count": len(sampled),
        "words": sampled,
        "total_available": len(word_combinations.list1),
    }

@app.post("/word/step2")
def step2(req: Step1Request):
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    try:
        available = word_combinations.get_available_list2_words(req.word1)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not available:
        raise HTTPException(status_code=400, detail=f"No verbs available for '{req.word1}'")
    
    count = req.count if req.count != -1 else len(available)
    sampled = sorted(random.sample(available, min(count, len(available))))

    # Repeat words to fill up to count if we have fewer than requested
    if len(sampled) < count:
        extra = random.choices(sampled, k=count - len(sampled))
        sampled = sorted(sampled + extra)

    print(sampled, count)
    return {
        "step": 2,
        "word1": req.word1,
        "list2_words": sampled,
        "count": len(sampled),
        "total_available": len(available),
    }


@app.post("/word/step3")
def step3(req: Step2Request):
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    try:
        available = word_combinations.get_available_list3_words(req.word1, req.word2)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not available:
        raise HTTPException(status_code=400, detail=f"No objects available for: {req.word1}, {req.word2}")
    
    count = req.count if req.count != -1 else len(available)
    sampled = sorted(random.sample(available, min(count, len(available))))

    # Repeat words to fill up to count if we have fewer than requested
    if len(sampled) < count:
        extra = random.choices(sampled, k=count - len(sampled))
        sampled = sorted(sampled + extra)

    print(sampled, count)
    return {
        "step": 3,
        "word1": req.word1,
        "word2": req.word2,
        "list3_words": sampled,
        "count": len(sampled),
        "total_available": len(available),
    }
# @app.post("/word/step2")
# def step2(req: Step1Request):
#     """
#     POST /word/step2 — Given a selected subject (word1), return available verbs.
    
#     Request body:
#     - word1: The selected subject
#     - count: Number of random verbs to return (default 8, use -1 for all)
#     """
#     if not word_combinations.list1:
#         raise HTTPException(status_code=400, detail="CSV not loaded")
#     try:
#         available = word_combinations.get_available_list2_words(req.word1)
#     except ValueError as e:
#         raise HTTPException(status_code=400, detail=str(e))
#     if not available:
#         raise HTTPException(status_code=400, detail=f"No verbs available for '{req.word1}'")
    
#     # Use count parameter or default to 8
#     count = req.count if req.count != -1 else len(available)
#     selected = sorted(random.sample(available, min(count, len(available))))
#     print(selected,count)
#     return {
#         "step": 2,
#         "word1": req.word1,
#         "list2_words": selected,
#         "count": len(selected),
#         "total_available": len(available),
#     }


# @app.post("/word/step3")
# def step3(req: Step2Request):
#     """
#     POST /word/step3 — Given selected subject (word1) and verb (word2), return available objects.
    
#     Request body:
#     - word1: The selected subject
#     - word2: The selected verb
#     - count: Number of random objects to return (default 8, use -1 for all)
#     """
#     if not word_combinations.list1:
#         raise HTTPException(status_code=400, detail="CSV not loaded")
#     try:
#         available = word_combinations.get_available_list3_words(req.word1, req.word2)
#     except ValueError as e:
#         raise HTTPException(status_code=400, detail=str(e))
#     if not available:
#         raise HTTPException(status_code=400, detail=f"No objects available for: {req.word1}, {req.word2}")
    
#     # Use count parameter or default to 8
#     count = req.count if req.count != -1 else len(available)
#     selected = sorted(random.sample(available, min(count, len(available))))
#     print(selected,count)
#     return {
#         "step": 3,
#         "word1": req.word1,
#         "word2": req.word2,
#         "list3_words": selected,
#         "count": len(selected),
#         "total_available": len(available),
#     }


@app.post("/word/step4")
def step4(req: FinalSelectionRequest):
    """
    POST /word/step4 — Validate the final word combination.
    
    Request body:
    - word1: The selected subject
    - word2: The selected verb  
    - word3: The selected object
    """
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    if not word_combinations.is_valid_combination(req.word1, req.word2, req.word3):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid combination: ({req.word1}, {req.word2}, {req.word3}) not found in CSV",
        )
    return {"step": 4, "selection": [req.word1, req.word2, req.word3], "is_valid": True, "message": "Valid combination!"}


# ═══════════════════════════════════════════════════════════════════════════════
# BACKWARD COMPATIBLE ENDPOINTS (legacy URLs)
# ═══════════════════════════════════════════════════════════════════════════════

@app.get(
    "/word/random8",
    summary="[LEGACY] Return 8 random subjects - use /word/step1 instead",
    description="This endpoint is kept for backward compatibility. Use /word/step1 instead.",
)
def random8(req_count: int = 8):
    """GET /word/random8 — returns randomly sampled subjects from list1 (legacy)."""
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    wsc = WordSelectionClient()
    sampled = wsc.step1(count=req_count)
    
    return {
        "count": len(sampled),
        "words": sampled,
        "total_available": len(word_combinations.list1),
    }


# Legacy POST /word/step1 — now redirects to step2 logic
@app.post("/word/step1_legacy")
def step1_legacy(req: Step1Request):
    """POST /word/step1_legacy — Given a selected subject, return available verbs (legacy, use /word/step2 instead)."""
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    try:
        available = word_combinations.get_available_list2_words(req.word1)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not available:
        raise HTTPException(status_code=400, detail=f"No verbs available for '{req.word1}'")
    
    count = req.count if req.count != -1 else len(available)
    selected = sorted(random.sample(available, min(count, len(available))))
    
    return {
        "word1": req.word1,
        "list2_words": selected,
        "count": len(selected),
        "total_available": len(available),
    }


# Legacy POST /word/step2 — now redirects to step3 logic
@app.post("/word/step2_legacy")
def step2_legacy(req: Step2Request):
    """POST /word/step2_legacy — Given subject and verb, return available objects (legacy, use /word/step3 instead)."""
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    try:
        available = word_combinations.get_available_list3_words(req.word1, req.word2)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not available:
        raise HTTPException(status_code=400, detail=f"No objects available for: {req.word1}, {req.word2}")
    
    count = req.count if req.count != -1 else len(available)
    selected = sorted(random.sample(available, min(count, len(available))))
    
    return {
        "word1": req.word1,
        "word2": req.word2,
        "list3_words": selected,
        "count": len(selected),
        "total_available": len(available),
    }


@app.post("/word/finalize")
def finalize(req: FinalSelectionRequest):
    """POST /word/finalize — Validate the final word combination (legacy, use /word/step4 instead)."""
    if not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    if not word_combinations.is_valid_combination(req.word1, req.word2, req.word3):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid combination: ({req.word1}, {req.word2}, {req.word3}) not found in CSV",
        )
    return {"selection": [req.word1, req.word2, req.word3], "is_valid": True, "message": "Valid combination!"}


# ── Art generation ────────────────────────────────────────────────────────────

@app.post("/art/generate")
def generate(req: GenerateArtRequest):
    if req.style not in ART_STYLES:
        raise HTTPException(status_code=400, detail=f"Unknown style '{req.style}'")

    words_provided = any([req.word1, req.word2, req.word3])

    if words_provided:
        if not all([req.word1, req.word2, req.word3]):
            raise HTTPException(status_code=400, detail="Provide word1, word2, and word3 together")
        if req.count != 1:
            raise HTTPException(status_code=400, detail="count must be 1 when using custom words")
        item = _generate_from_specific_words(req.style, req.word1, req.word2, req.word3, req.save_to_disk)
        return {"count": 1, "results": [item]}

    wsc = WordSelectionClient()
    results = []
    for _ in range(req.count):
        try:
            w1, w2, w3 = wsc.pick_random_combo()
            item = _generate_from_specific_words(req.style, w1, w2, w3, req.save_to_disk)
            results.append(item)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    return {"count": len(results), "results": results}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def list_available_styles():
    print("\nAvailable Art Styles:")
    print("-" * 50)
    for key, cfg in ART_STYLES.items():
        print(f"  {key:<20} {cfg['name']}")
    print("-" * 50)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="AI ART backend")
    parser.add_argument("--serve",       action="store_true")
    parser.add_argument("--host",        default="0.0.0.0")
    parser.add_argument("--port",        type=int, default=8991)
    parser.add_argument("--style",       default="realistic")
    parser.add_argument("--count",       type=int, default=1)
    parser.add_argument("--list-styles", action="store_true")
    args = parser.parse_args()

    if args.serve:
        import uvicorn
        if not word_combinations.list1:
            print("ERROR: combinations.csv not found or empty")
            return
        print(f"Starting AI ART backend at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.list_styles:
        list_available_styles()
        return

    if args.style not in ART_STYLES:
        print(f"Error: Unknown style '{args.style}'")
        list_available_styles()
        return

    print(f"Generating {args.count} image(s) — style: {ART_STYLES[args.style]['name']}")


if __name__ == "__main__":
    main()