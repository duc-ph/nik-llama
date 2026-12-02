"""How many tries until a base-model post passes QC, under alternative sampling settings?

Same procedure as generate_base.py (same prompts, same QC, regenerate until it passes,
cap via --max-attempts), but with an alternative sampling config (see CONFIGS). Compare the
resulting attempts-per-post with base_generations.jsonl (default settings: T=0.6, top_p=0.9).
"""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

from common import OUT, load_eval_posts, pick_shots, split_first_paragraph
from generate_base import MAX_ATTEMPTS, build_prompt, is_post_valid

CONFIGS = {
    "t1_p095_rp11": {"temperature": 1.0, "top_p": 0.95, "repetition_penalty": 1.1},  # tried first: ~4x worse
    "freq03": {"temperature": 0.6, "top_p": 0.9, "frequency_penalty": 0.3},
    "pres03": {"temperature": 0.6, "top_p": 0.9, "presence_penalty": 0.3},
    "minp01": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.1},
}
PARAMS = None  # set from --config


def complete(url, prompt, seed):
    body = {"model": "base", "prompt": prompt, "max_tokens": 2000, "seed": seed,
            "stop": ["### Title:", "<|end_of_text|>"], **PARAMS}
    req = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["choices"][0]["text"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:18000")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS,
                    help="total attempts per post (cumulative across runs)")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="added to every seed, so restarted posts don't replay earlier samples")
    ap.add_argument("--redo-failed", action="store_true",
                    help="continue posts whose latest record failed QC, from where they stopped")
    args = ap.parse_args()
    global PARAMS
    PARAMS = CONFIGS[args.config]

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=8)
    gen_shots, _ = pick_shots()
    posts = load_eval_posts()
    out_path = OUT / f"sampling_{args.config}.jsonl"
    done = {r["title"]: r for r in map(json.loads, open(out_path))} if out_path.exists() else {}

    def work(title):
        first_par, _ = split_first_paragraph(posts[title]["original"])
        prompt = build_prompt(gen_shots, title, first_par)
        start = done[title]["attempts"] if title in done else 0  # fresh seeds on redo
        for attempt in range(start, args.max_attempts):
            for _ in range(3):  # transient errors don't count as attempts
                try:
                    cont = complete(args.url, prompt, seed=args.seed_offset + attempt)
                    full = f"{first_par}\n{cont}".strip()
                    ok = bool(cont) and is_post_valid(
                        f"### Title: {title}\n\n### Content: \n{full}", client)
                    break
                except Exception as e:
                    print(f"[retry] {title}: {e!r}", flush=True)
            else:
                return None
            if ok:
                break
        return {"title": title, "config": args.config, "params": PARAMS, "text": full, "attempts": attempt + 1, "passed_qc": ok,
                "seed_offset": args.seed_offset}

    if args.redo_failed:
        todo = [t for t in posts if t in done and not done[t]["passed_qc"]]
    else:
        todo = [t for t in posts if t not in done]
    print(f"{len(todo)} posts to run", flush=True)
    with open(out_path, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(work, t) for t in todo])):
            r = fut.result()
            if r:
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[{i+1}/{len(todo)}] attempts={r['attempts']} qc={r['passed_qc']} {r['title']}", flush=True)


if __name__ == "__main__":
    main()
