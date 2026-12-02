"""Shared helpers for the base-vs-finetuned eval."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "eval" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 1234
N_GEN_SHOTS = 6      # few-shot posts given to the base model
N_JUDGE_SHOTS = 5    # few-shot posts given to the judge (disjoint from the above)
MAX_SHOT_WORDS = 450  # keep few-shot posts short so the prompt stays compact


def clean(text: str) -> str:
    """Same cleanup as synthesize_result.ipynb's parse_article."""
    return (text.replace("<|end_of_text|>", "")
                .replace(" ,", ",").replace(" .", ".").strip())


def parse(text: str) -> tuple[str, str]:
    marker = "\n\n### Content: \n"
    i = text.find(marker)
    return text[len("### Title: "):i], clean(text[i + len(marker):])


def split_first_paragraph(content: str) -> tuple[str, str]:
    first, _, rest = content.partition("\n")
    return first, rest.strip()


def format_post(title: str, content: str) -> str:
    """Training-data format, minus the EOS token."""
    return f"### Title: {title}\n\n### Content: \n{content}"


def load_train() -> list[tuple[str, str]]:
    with open(DATA / "training_data_before_2025.jsonl") as f:
        return [parse(json.loads(l)["text"]) for l in f]


def pick_shots() -> tuple[list, list]:
    """Deterministic, disjoint few-shot sets for the generator and the judge."""
    pool = [p for p in load_train() if 120 <= len(p[1].split()) <= MAX_SHOT_WORDS]
    rng = random.Random(SEED)
    picked = rng.sample(pool, N_GEN_SHOTS + N_JUDGE_SHOTS)
    return picked[:N_GEN_SHOTS], picked[N_GEN_SHOTS:]


def load_eval_posts() -> dict:
    """title -> {original, ckpt_800, ckpt_1628} (already cleaned)."""
    path = ROOT / "unsloth" / "outputs" / "all_posts_with_claude_selection.json"
    with open(path) as f:
        d = json.load(f)
    return {t: {k: v[k] for k in ("original", "ckpt_800", "ckpt_1628")} for t, v in d.items()}
