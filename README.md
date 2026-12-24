# OpenFrontier-10K

> **Dataset on Hugging Face:** https://huggingface.co/datasets/aimar00/OpenFrontier-10K

**OpenFrontier-10K** is an open, verified, multi-teacher reasoning and reinforcement-learning dataset built specifically for **open AI research and post-training of small, open-weights AI models** — and for researchers who want to inspect **how frontier models think, reason, verify, and abstain** across hard technical domains.

Examples in the main split pair frontier-hard tasks with programmatically verified final solutions — **`97.4%` (`9,791 / 10,051`)** include a full `<think>...</think>` first-principles reasoning trace (the remaining `260` rows are direct verified answers) — spanning **AI/ML research, systems & SWE engineering, mathematics, GPU kernels, cybersecurity, long-context reasoning, and low-hallucination / low-false-refusal calibration**.

All examples are **13-gram decontaminated** against held-out December 2026 frontier evaluation benchmarks so post-training gains reflect genuine generalization rather than memorization.

---

## Subsets & What Each One Is For

| Config (`subset`) | Rows | Format | What It Is Used For |
| :--- | ---: | :--- | :--- |
| **`default`** *(main)* | **10,051** | Chat `messages` + `prompt`, `reasoning`, `solution` | **Supervised Fine-Tuning (SFT)** & **On-Policy Distillation (OPD)** — teaches deep step-by-step reasoning, GPU kernel fusion, SWE/CLI debugging, research-level math/science, calibrated abstention (not hallucinating), and helpful non-preachy responses. |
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

- **Verified tasks:** `10,051` (`9,791` / `97.4%` with full `<think>...</think>` reasoning traces; `260` direct answers)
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

1. **Stage 1 — SFT / Distillation (`default` config):** Fine-tune your base/instruct model on `messages` (`10,051` verified traces) to instill deep `<think>` reasoning, kernel/SWE competence, and calibrated abstention.
2. **Stage 2 — Preference Tuning (`preferences_clean` config):** Run DPO / SimPO / ORPO on the `642` clean `(chosen, rejected)` pairs to suppress real frontier reasoning & repetition-loop failure modes.
3. **Stage 3 — RLVR / GRPO (`rollouts` config):** Use the `2,084` rollouts across `722` groups (`group_id`, 3-valued reward `{-0.5, 0.0, 1.0}`) — or pair with live verifiers — to sharpen pass@1 accuracy and anti-hallucination calibration.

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

### Generation Statistics (On Training Prompts Only)

Aggregate statistics from generating and verifying `OpenFrontier-10K` across `~20k` total attempts (these reflect difficulty on the curated training prompts, not official benchmark scores):

| Teacher Model | Avg Output Tokens | Avg `<think>` Tokens | Loop Rate |
| :--- | ---: | ---: | ---: |
| `anthropic/claude-fable-5-2` | ~5,079 | ~3,822 | 2.2% |
| `anthropic/claude-opus-5-5` | ~4,508 | ~3,232 | 1.5% |
| `google/gemini-4-neon` | ~3,015 | ~1,057 | 0.9% |

---

## Schema Reference

- **`default`:** `id`, `messages`, `prompt`, `reasoning`, `solution`, `domain`, `source`, `model`, `difficulty`, `output_tokens`, `verified`
- **`preferences_clean`:** `id`, `prompt`, `chosen`, `rejected`, `domain`, `source`, `chosen_model`, `rejected_model`, `rejected_reason`
- **`preferences`:** same as `preferences_clean` + `is_infra_error` (`bool`)
- **`rollouts`:** `id`, `group_id`, `prompt`, `completion`, `passed`, `reward` (`-0.5` loop/error penalty, `0.0` wrong answer, `1.0` verified pass), `advantage`, `domain`, `model`, `output_tokens`

---

## Changelog & Independent Audit

- **v1.1 (2026-12-24):**
  - Added **`preferences_clean`** (`642` rows) removing `422` sandbox missing-package / `pip` errors (`ModuleNotFoundError` / `CalledProcessError`) from `preferences`, and added `is_infra_error` to the full `preferences` split for backward compatibility.
  - Relabeled `240` repetition-loop rejections (`trace_verified`, `kernel_syntax_ok`, `mcq_match`, `tests_passed`, `exact_match` where `loop_detected=True`) to explicit `loop_detected:<verifier_reason>` labels.
  - Added explicit **`group_id`** (`722` groups) to `rollouts` and corrected documentation to reflect the exact 3-valued reward distribution (`-0.5`: `294`, `0.0`: `1,086`, `1.0`: `704`).
  - *Thanks to **Alex Bone** (`@Vikingdude81` / `@cryptus_radarus`) for the [independent local audit](https://huggingface.co/datasets/aimar00/OpenFrontier-10K/discussions/1) that caught all three issues.*
- **v1.0 (2026-12-23):** Initial public release (`default` 10,051, `preferences` 1,064, `rollouts` 2,084) + Parquet `row_group_size=250` viewer optimization.

---

## License & Provenance

- **Curation, synthetic splits, verification labels, and dataset packaging:** Released under the **MIT License**.
- **Upstream prompts:** Prompts sourced from open academic and community datasets retain their original upstream licenses and attribution (see `source` column per row). Gated benchmark sets and held-out evaluation lockboxes are strictly excluded.
