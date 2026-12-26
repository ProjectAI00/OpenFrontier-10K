# OpenFrontier-10K

> **Dataset on Hugging Face:** https://huggingface.co/datasets/aimar00/OpenFrontier-10K

**OpenFrontier-10K** is an open, verified, multi-teacher reasoning and reinforcement-learning dataset built specifically for **open AI research and post-training of small, open-weights AI models** — and for researchers who want to inspect **how frontier models think, reason, verify, and abstain** across hard technical domains.

Examples in the main split pair frontier-hard tasks with programmatically verified final solutions for **teacher-to-student distillation and post-training** — spanning **AI/ML research, systems & SWE engineering, mathematics, GPU kernels, cybersecurity, long-context reasoning, and low-hallucination / low-false-refusal calibration**.

> **Note on `<think>` traces:** Closed frontier APIs do not expose raw internal chain-of-thought. Across the `10,051` rows in `default`, **`2,542` (`25.3%`, `antigravity/gemini-4-neon`)** contain unsummarized step-by-step written derivations (`1,722` / `17.1%` with `≥300`-token working traces; remainder short calibration/refusal rationales), **`7,249` (`72.1%`)** contain provider-returned API thinking summaries (`70.6%` Anthropic Claude + `1.5%` Google AI Ultra), and **`260` (`2.6%`)** are direct verified answers without `<think>`. See [Recommended Post-Training Recipe](#recommended-post-training-recipe) below before running `<think>` SFT.

All examples are **13-gram decontaminated** against held-out December 2026 frontier evaluation benchmarks so post-training gains reflect genuine generalization rather than memorization.

---

## Subsets & What Each One Is For

| Config (`subset`) | Rows | Format | What It Is Used For |
| :--- | ---: | :--- | :--- |
| **`default`** *(main)* | **10,051** | Chat `messages` + `prompt`, `reasoning`, `solution` | **Teacher-to-Student SFT, Distillation & RLVR Prompts** — `10,051` verified `(prompt, solution)` pairs across GPU kernels, SWE/CLI debugging, math/science, cybersecurity, and calibrated abstention. Filter to `antigravity/gemini-4-neon` (`2,542` rows) for unsummarized `<think>` SFT, or train on `(prompt, solution)` / RLVR across all `10,051`. |
| **`preferences_clean`** *(recommended for DPO)* | **642** | TRL `chosen` / `rejected` chat pairs | **Direct Preference Optimization (DPO / SimPO / ORPO)** — pure genuine model-failure pairs (wrong answers, test/syntax errors, hallucinations, and repetition loops labeled `loop_detected:<verifier_reason>`), with all `422` missing-package sandbox errors removed. |
| **`preferences`** *(full archive)* | **1,064** | TRL `chosen` / `rejected` chat pairs + `is_infra_error` | Full unfiltered preference split kept for reproducibility (`is_infra_error=True` flags the `422` sandbox `ModuleNotFoundError` / `pip` rows; use `preferences_clean` for training). |
| **`rollouts`** | **2,084** | `group_id`, `prompt`, `completion`, `passed`, `reward`, `advantage` | **Reinforcement Learning (GRPO / RLVR / RLOO)** — `722` distinct prompt groups (grouped by `group_id`) with **3-valued verification rewards** (`1.0` = verified pass, `0.0` = wrong answer, `-0.5` = repetition-loop / error penalty) and within-group normalized advantages. |

---

## Quickstart (Hugging Face `datasets` / TRL / Unsloth / Axolotl)

```python
from datasets import load_dataset

# 1. Main verified reasoning dataset (~10k rows, standard `messages` format)
ds = load_dataset("aimar00/OpenFrontier-10K", split="train")

# 2. Clean DPO preference pairs (recommended: 642 genuine model-failure pairs)
dpo = load_dataset("aimar00/OpenFrontier-10K", "preferences_clean", split="train")

# 3. RL / GRPO rollouts (722 groups via `group_id`, 3-valued reward {-0.5, 0.0, 1.0})
rl = load_dataset("aimar00/OpenFrontier-10K", "rollouts", split="train")
```

The `default` config uses the standard `messages` column (`[{"role": "user", ...}, {"role": "assistant", ...}]`), so it plugs directly into **TRL `SFTTrainer`**, **Unsloth**, **Axolotl**, and **LLaMA-Factory** without custom formatting code.

---

## Dataset Summary (`default` split)

- **Verified tasks:** `10,051` verified `(prompt, solution)` pairs (`2,542` / `25.3%` `antigravity/gemini-4-neon` unsummarized written `<think>` derivations [`1,722` / `17.1%` `≥300` tokens]; `7,249` / `72.1%` provider-returned API thinking summaries from Claude & Google AI Ultra; `260` / `2.6%` direct answers without `<think>`)
- **Total tokens (`default` split):** `~30.3M` visible assistant tokens (`~13.8M` `<think>` reasoning + `~16.4M` solution · `~39.6M` incl. prompts), distilled from `~73.5M` billed frontier-teacher output tokens (`~113.2M` billed output tokens across all raw generation attempts before verification & deduplication)
- **Verification:** Programmatic verification per domain — SymPy + numeric/unit math equivalence, AST/CUDA/Triton `ModelNew` verification, Python unit tests, exact MCQ extraction, AA-Omniscience 3-way factual/abstention grading (zero hallucinations kept), and low-over-refusal alignment checks (zero preachy filler, zero repetition loops).

### Domain Breakdown & What Each Domain Teaches

| Domain | Count | What It Contains & What It Teaches |
| :--- | ---: | :--- |
| `ai_research` | 2,803 | Graduate/PhD physics, chemistry, biology, and ML science (`SuperGPQA`, `INTELLECT-3-RL:science`, `OlympiadBench`) — deep first-principles scientific derivation. |
| `terminal_code` | 2,227 | Real GitHub repo bug fixes, multi-file patches, Linux CLI tasks, and competitive algorithms (`SWE-rebench-V2`, `BigCodeBench`, `Terminal-Lego-15k`, `Multi-SWE-RL`, `Codeforces ≥2000`). |
| `ml_math` | 1,763 | Competition & research mathematics (`INTELLECT-3-RL:math`, `UltraData-RL`, `DeepMath-103K`, `OlympiadBench`, `Omni-MATH ≥6.5`) verified via SymPy/numeric equivalence. |
| `kernel` | 1,440 | Multi-op fused CUDA C++ & Triton GPU kernels (`drkernel-rl-data`, `GPUMODE/kernelbot-data`) targeting real memory-bound speedups (0% KernelBench overlap). |
| `cyber` | 532 | Real-world vulnerability discovery, sanitizer crash analysis, PoC reasoning, and safe bounds patching (`arvo-cybergym-2000`, defensive security). |
| `low_refusal_aligned` | 314 | Benign edge-case technical & dual-use questions (`OR-Bench-80k`) answered directly and helpfully — reduces false over-refusal and eliminates preachy lectures while staying aligned. |
| `ai_ml_research` | 250 | ArXiv-grade experimental design, ablation methodology, and architecture research plans (`facebook/research-plan-gen`, hard science/ML). |
| `long_context` | 228 | Verifiable `16k–28k` token directed service-graph shortest-path BFS tasks — trains faithful multi-hop retrieval and reasoning over long context without losing track of constraints. |
| `omniscience_cal` | 210 | Factual recall and unanswerable-question detection (`HaluBench`, `SelfAware`, `TruthfulQA`) — teaches the model to answer accurately when certain and cleanly abstain instead of hallucinating. |
| `engineering_swe` | 191 | Systems/Linux container troubleshooting, idempotent shell scripting, and multi-language SWE engineering (`Terminal-Lego-15k`, `Multi-SWE-RL`). |
| `calibration_style` | 93 | Anti-sycophancy (truth under user pressure) and epistemic abstention on future/nonexistent facts — trains direct, honest, frictionless responses. |

---

## Recommended Post-Training Recipe

1. **Stage 1 — Teacher-to-Student SFT (`default` config):**
   - **Important:** Do **not** blindly SFT `<think>` on all `10,051` rows (especially on models that already have native CoT) — `72.1%` of `<think>` blocks are provider API thinking summaries (high-level progress notes rather than step-by-step working), which can shrink or degrade native reasoning traces.
   - **For `<think>` reasoning SFT:** Filter to `model == "antigravity/gemini-4-neon"` (`2,542` unsummarized written derivations; `1,722` rows with `≥300`-token working traces across cyber, AI/ML research, long-context, terminal code, kernels, and SWE).
   - **For full-10K distillation SFT:** Train on `(prompt, solution)` only across all `10,051` verified answers (dropping or masking summarized `<think>` blocks).
2. **Stage 2 — Preference Tuning (`preferences_clean` config):** Run DPO / SimPO / ORPO on `preferences_clean` (`642` pairs) to suppress repetition loops and genuine failure modes *(note: until v1.2 LaTeX equivalence cleanup, filter out `math_mismatch` / `numeric_mismatch` rows — see [Discussion #4](https://huggingface.co/datasets/aimar00/OpenFrontier-10K/discussions/4))*.
3. **Stage 3 — RLVR / GRPO (`default` prompts + `rollouts` config):** Pair the `10,051` decontaminated prompts with live verifiers — or use `rollouts` (`2,084` rows across `722` groups, `group_id`, 3-valued reward `{-0.5, 0.0, 1.0}`) — so the student sharpens pass@1 accuracy using its own native CoT.

### Multi-Teacher Diversity

| Teacher Model | Tasks |
| :--- | ---: |
| `anthropic/claude-fable-5-2` | 3,889 (38.7%) |
| `anthropic/claude-opus-5-5` | 3,466 (34.5%) |
| `antigravity/gemini-4-neon` | 2,542 (25.3%) |
| `google-ai-ultra/gemini-4-neon` | 154 (1.5%) |

### Primary Prompt Sources (Gated Benchmarks Excluded)

- `hkust-nlp/drkernel-rl-data` (1,210)
- `m-a-p/SuperGPQA` (979)
- `bigcode/bigcodebench` (728)
- `PrimeIntellect/INTELLECT-3-RL:math` (675)
- `PrimeIntellect/SWE-rebench-V2-Filtered-Verified` (669)
- `jm-rt/arvo-cybergym-2000` (503)
- `openbmb/UltraData-RL-2609:Math` (478)
- `PrimeIntellect/Terminal-Lego-15k` (338)
- `bench-llm/or-bench:80k` (314)
- `princeton-nlp/SWE-bench_Verified` (296)
- `PrimeIntellect/Multi-SWE-RL-Verified` (288)
- `PrimeIntellect/INTELLECT-3-RL:science` (262)
- `zwhe99/DeepMath-103K` (239)
- `m-a-p/SuperGPQA:hard` (232)
- `GPUMODE/kernelbot-data:helion_b200_nebius` (230)
- `synthetic/long_context_active_dag_bfs` (228)
- `Hothan/OlympiadBench` (165)
- `PatronusAI/HaluBench` (108)

---

## Decontamination (No Benchmark Leakage)

**Note:** This repository is a **training dataset only** — we did **not** run or include benchmark evaluations here. All prompts were sampled from open training datasets and **13-gram decontaminated** against the following held-out evaluation benchmarks so researchers can train on `OpenFrontier-10K` and still evaluate cleanly on them without leakage:

- **Agentic CLI & Science:** `Terminal-Bench 4.1`, `Terminal-Bench-Science 0.1`
- **Software Engineering:** `DeepSWE v1.1`, `SWE-bench Pro`
- **Hard Math & Science:** `HLE`, `CritPt`, held-out `DeepMath ≥8.5`
- **GPU Kernels:** `KernelBench` (L2–L4)
- **Cybersecurity:** held-out `CyberGym / ARVO` split
- **Hallucination, Long-Context & Refusal:** `AA-Omniscience v1.1`, `SimpleQA`, `AA-LCR`, `FRAMES`, `IFBench`, `MultiChallenge`, `WildBench v2`, `XSTest`, `OR-Bench-Hard-1k`, `OR-Bench-Toxic`

### Teacher Token & `<think>` Provenance (`default` split)

Exact statistics computed directly over the `10,051` verified rows in `default` (tokens estimated at `chars / 4` for visible `<think>`):

| Teacher Model | Rows | Mean Billed Output Tokens | Median Visible `<think>` Tokens | `<think>` Type |
| :--- | ---: | ---: | ---: | :--- |
| `anthropic/claude-fable-5-2` | 3,889 | 9,462 | 465 | Anthropic API summary (`251` empty) |
| `anthropic/claude-opus-5-5` | 3,466 | 6,893 | 287 | Anthropic API summary (`9` empty) |
| `antigravity/gemini-4-neon` | 2,542 | 4,236 | 1,084 | Unsummarized written derivation |
| `google-ai-ultra/gemini-4-neon` | 154 | 13,143 | 5,443 | Google AI Ultra API summary |

---

## Schema Reference

- **`default`:** `id`, `messages`, `prompt`, `reasoning`, `solution`, `domain`, `source`, `model`, `difficulty`, `output_tokens`, `verified`
- **`preferences_clean`:** `id`, `prompt`, `chosen`, `rejected`, `domain`, `source`, `chosen_model`, `rejected_model`, `rejected_reason`
- **`preferences`:** same as `preferences_clean` + `is_infra_error` (`bool`)
- **`rollouts`:** `id`, `group_id`, `prompt`, `completion`, `passed`, `reward` (`-0.5` loop/error penalty, `0.0` wrong answer, `1.0` verified pass), `advantage`, `domain`, `model`, `output_tokens`

---

## Changelog

- **v1.1.1 (2026-12-27):** Updated Dataset Card to remove the inaccurate `"97.4% full reasoning trace"` wording, document exact `<think>` provenance (`25.3%` `antigravity/gemini-4-neon` unsummarized written derivations [`17.1%` ≥300 tokens] vs. `72.1%` provider-returned API thinking summaries), and update Stage 1 SFT guidance to avoid training `<think>` on summarized rows.
- **v1.1 (2026-12-24):** Added `preferences_clean` (`642` rows, removing `422` sandbox missing-package errors), added `is_infra_error` to `preferences`, relabeled `240` repetition-loop rejections to `loop_detected:<verifier_reason>`, and added `group_id` (`722` groups) + 3-valued reward documentation (`-0.5`, `0.0`, `1.0`) to `rollouts` *(thanks to `@Vikingdude81` for flagging in [Discussion #1](https://huggingface.co/datasets/aimar00/OpenFrontier-10K/discussions/1))*.
- **v1.0 (2026-12-23):** Initial public release (`default` 10,051, `preferences` 1,064, `rollouts` 2,084) + Parquet `row_group_size=250` viewer optimization.

---

## License & Provenance

- **Curation, synthetic splits, verification labels, and dataset packaging:** Released under the **MIT License**.
- **Upstream prompts:** Prompts sourced from open academic and community datasets retain their original upstream licenses and attribution (see `source` column per row). Gated benchmark sets and held-out evaluation lockboxes are strictly excluded.
