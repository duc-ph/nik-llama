"""Generate blog posts with the *base* Llama 3.1 70B (4-bit) using few-shot prompting.

Talks to a vLLM OpenAI-compatible server (default http://localhost:8000, e.g. via
an SSH tunnel to the GPU box). Applies the same Claude quality filter used for the
finetuned outputs and regenerates posts that fail it.
"""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

from common import OUT, format_post, load_eval_posts, pick_shots, split_first_paragraph

MAX_ATTEMPTS = 50  # effectively "until it passes QC"; cap only guards against infinite loops
QC_MODEL = "claude-sonnet-5-5"


def build_prompt(shots, title, first_par) -> str:
    parts = [format_post(t, c) for t, c in shots]
    parts.append(format_post(title, first_par) + "\n")
    return "\n\n\n".join(parts)


def complete(url: str, prompt: str, seed: int) -> str:
    body = {
        "model": "base",
        "prompt": prompt,
        "max_tokens": 2000,
        # Llama 3.1 generation_config defaults, i.e. what model.generate() used for the finetune
        "temperature": 0.6,
        "top_p": 0.9,
        "seed": seed,
        "stop": ["### Title:", "<|end_of_text|>"],
    }
    req = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["choices"][0]["text"].strip()


def is_post_valid(post_text: str, client: anthropic.Anthropic) -> bool:
    """Same prompt as unsloth/inference.py (Opus 3 is retired, so Sonnet does it)."""
    prompt = (
        "You are a content quality evaluator. Given the following blog post, determine if it is well-structured, "
        "coherent, and free from anomalies such as endless character streams or abrupt transitions. A common error is that paragraphs shouldn't start with 't. e.g. 'their cups.\n't a small detail' means a bad post.\n\n"
        f"Blog Post:\n{post_text}\n\n"
        "Respond with 'Yes' if the post is acceptable, or 'No' if it should be rejected. Respond with only one word."
    )
    resp = client.messages.create(
        model=QC_MODEL, max_tokens=2000, output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip().lower()
    return text.startswith("yes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS,
                    help="total attempts per post (cumulative across runs)")
    ap.add_argument("--redo-failed", action="store_true",
                    help="keep regenerating posts whose latest record failed QC")
    args = ap.parse_args()

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=8)
    gen_shots, _ = pick_shots()
    posts = load_eval_posts()
    out_path = OUT / "base_generations.jsonl"
    done = {}
    if out_path.exists():
        done = {r["title"]: r for r in map(json.loads, open(out_path))}

    def work(title):
        first_par, _ = split_first_paragraph(posts[title]["original"])
        prompt = build_prompt(gen_shots, title, first_par)
        start = done[title]["attempts"] if title in done else 0  # fresh seeds on redo
        for attempt in range(start, args.max_attempts):
            cont = complete(args.url, prompt, seed=attempt)
            full = f"{first_par}\n{cont}".strip()
            ok = bool(cont) and is_post_valid(f"### Title: {title}\n\n### Content: \n{full}", client)
            if ok:
                break
        return {"title": title, "base": full, "attempts": attempt + 1, "passed_qc": ok}

    if args.redo_failed:
        todo = [t for t in posts if t in done and not done[t]["passed_qc"]]
    else:
        todo = [t for t in posts if t not in done]
    print(f"{len(todo)} posts to generate ({len(done)} cached)")
    def safe(title):
        for _ in range(3):
            try:
                return work(title)
            except Exception as e:
                print(f"[retry] {title}: {e!r}")
        return None

    with open(out_path, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(safe, t) for t in todo]
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            if r is None:
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i+1}/{len(todo)}] attempts={r['attempts']} qc={r['passed_qc']} {r['title']}", flush=True)

if __name__ == "__main__":
    main()
