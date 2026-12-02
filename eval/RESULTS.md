# Evaluation: Fine-tuned vs. Base Llama 3.1 70B

How much does fine-tuning help, compared with prompting the base model with examples of the author's posts (few-shot prompting)?

## Setup

| | |
|---|---|
| **Eval set** | All 102 held-out posts from 2025 (`data/val_data_2025_onward.jsonl`), none seen in training |
| **Task** | Given the title and first paragraph, write the rest of the post |
| **Fine-tuned model** | Existing generations from ckpt-800 (lowest val loss) and ckpt-1628 (final, overfitted), taken from `unsloth/outputs/` |
| **Base model** | `unsloth/Meta-Llama-3.1-70B-bnb-4bit` (same 4-bit base as the fine-tune), served with vLLM on 1×A100 80GB |
| **Base prompt** | 6 few-shot training posts (fixed, random seed) in the training format, then the target title and first paragraph |
| **Quality check (QC)** | The repo's original prompt (`unsloth/inference.py`), run on `claude-sonnet-5-5` because Claude 3 Opus is retired |
| **Style judge** | `claude-sonnet-5-5`, given 5 example posts by the author (different from the generator's) |

The fine-tuned outputs went through a QC loop that regenerated a post until Claude accepted it. The base model got the same treatment: for each post, it generated until one output passed QC.

## 1. Sampling settings: attempts until a base-model output passes QC

The base model with few-shot prompting often degenerates: it repeats lines in loops, repeats whole paragraphs, or doesn't stop. To fix this, we compared several sampling settings by how many attempts each post needed before an output passed QC (capped at 30; posts that never passed count as 30).

| Setting | Parameters | Mean attempts (95% CI) | Median | Passed on 1st try | Passed within 5 | No pass within 30 |
|---|---|---|---|---|---|---|
| default | T=0.6, top_p=0.9 | 9.8 (7.8–11.8) | 5 | 18 | 54 | 17 |
| **freq03** | T=0.6, top_p=0.9, **frequency_penalty=0.3** | **5.1 (3.8–6.4)** | **2** | **37** | 74 | **3** |
| pres03 | T=0.6, top_p=0.9, presence_penalty=0.3 | 7.0 (5.2–8.9) | 3 | 23 | 74 | 13 |
| minp01 | T=1.0, min_p=0.1 | 6.3 (4.7–8.0) | 3 | 32 | 76 | 7 |
| rp11 | T=1.0, top_p=0.95, repetition_penalty=1.1 | stopped early: about **4× worse** than default on matched posts | | | | |

n = 102 posts per setting. CIs are bootstrapped over posts.

- **`freq03` is the best setting.** It halves the mean attempts relative to the default, doubles the first-try pass rate (18 → 37), and leaves only 3 posts that can't pass within 30 attempts, against 17 for the default. `frequency_penalty` applies only to tokens the model has already generated, and it grows with each repeat, so it targets loops directly.
- **`repetition_penalty` hurts.** In vLLM and HF it also penalizes tokens in the prompt, which means the author's own vocabulary in the few-shot examples.
- **Some posts are effectively unpassable.** Two posts' *original* text fails this QC: their openings read as abrupt to the checker. Most of the posts that stay stuck under every setting are ones where the model's continuation contradicts itself, not ones where it loops.

## 2. Style: fine-tuned vs. base model (`freq03`)

For each post, the base model's passing `freq03` output went head to head against each fine-tuned checkpoint. The judge sees the author's example posts, the title and opening, and two anonymized continuations, and picks the one closer to how this author writes. Each pair is judged in both A/B orders. A post scores 1 if the fine-tune wins both orders, 0.5 if the orders disagree, and 0 if the base wins both.

| Checkpoint | Fine-tune win rate, all posts (n=101) | Only posts where the fine-tune output also passes Sonnet QC |
|---|---|---|
| ckpt-800 (lowest val loss) | 42.6% (95% CI 34–51%) | 49.1% (36–62%), n=55 |
| **ckpt-1628 (overfitted)** | **67.3% (95% CI 59–76%)** | **70.3% (59–81%)**, n=59 |

- **ckpt-1628 clearly beats the base model**, and it holds up when both sides must pass the same QC.
- **ckpt-800 is no better than the base model with `freq03`**, even though its validation loss is the lowest. For matching an author's style, the overfitted checkpoint is the one to use, which agrees with the earlier Claude pick between the two checkpoints (1628 chosen in 72/102 posts).
- **Position bias is negligible:** the judge picked slot A 53% of the time.
- **For reference, the first run inflated the fine-tune's lead.** Against unfiltered base outputs (default sampling, at most 5 QC attempts), the fine-tune won 81% (ckpt-800) and 90% (ckpt-1628). Much of that margin came from base-model degeneration, not style.

## Caveats

- **QC model mismatch:** the fine-tune's outputs passed QC with Claude 3 Opus; the base outputs passed QC with Sonnet 5.5, which is stricter. Sonnet rejects about 40% of the fine-tune outputs that Opus accepted. The right-hand column of the style table controls for this.
- **QC prompt:** the attempt counts in section 1 used the original QC prompt plus one added sentence ("Respond with only one word."), with the verdict parsed from the first word of the reply.
- **No fine-tune attempt counts:** the repo doesn't record how many attempts the fine-tuned model needed, so its QC pass rate can't be compared with the base model's.
- **One post excluded from the style comparison:** *No Reaction Is a Good Reaction* had no passing `freq03` output, and its original also fails QC.
- **Partial runs:** the `pres03` and `minp01` runs were stopped while a few posts were still failing after more than 30 attempts. Those posts count as 30.

## Files

Everything is in `eval/`:

| File | Contents |
|---|---|
| `generate_base.py` | Base-model generation with the default settings, regenerating until QC passes |
| `sampling_experiment.py` | Retry-until-QC-pass under the other sampling settings |
| `attempts_until_pass.py` | Same measurement using the original QC prompt verbatim with structured output, saving every candidate (written but not run) |
| `judge.py` | Pairwise style judge |
| `progress.py` | Progress report for runs in flight |
| `outputs/sampling_*.jsonl`, `outputs/base_generations.jsonl` | Generated posts with their attempt counts |
| `outputs/judgments_freq03.jsonl`, `outputs/summary_freq03.json` | Every judgment with the judge's reasoning, and the totals |
