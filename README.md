# afri-fastslow

Code for the experiments on **comprehension and test-time thinking in African-language
mathematical reasoning**. The study asks when extended reasoning ("thinking") helps a
language model solve grade-school math problems written in African languages, and whether
the benefit depends on how well the model understands the question in the first place.

All measurements are automatic. The pipeline generates every answer, probe and translation
on GPUs in one scheduled session. It then scores the outputs and runs the statistical tests
on CPU.

## Hypotheses

The confirmatory tests are fixed in `configs/experiment.yaml` (`analysis:`) and
implemented in `fastslow/analysis/hypotheses.py`.

| | Hypothesis | Test |
|---|---|---|
| **H1** | The thinking gain is larger for questions the model comprehends better. | Logistic regression of correctness on thinking level × item comprehension (chrF++ of the model's own English translation, z-scored within language), language fixed effects, standard errors clustered by item. |
| **H2** | Giving the model an English translation of the question increases the gain from thinking. | Difference-in-differences of the thinking gain, NLLB-translated input vs native input, pooled over Amharic, Oromo, Hausa and Yoruba. Two-level bootstrap stratified by language. |
| **H3** | Naming the language of the question helps only where the model misidentifies it. | Correct language tag vs a placebo sentence of the same form, per language. One-sided test where forced-choice identification accuracy is below 50%, with Holm correction across those languages. Elsewhere, an equivalence test (TOST, ±5 points). |
| **H4** | Training on African languages raises comprehension and the native-input thinking gain, and the advantage shrinks on translated input. | Qwen3.5-9B vs Sunflower-Qwen3.5-9B (the same base after African-language training), paired by item. |

The size sweep, prompt-format sensitivity, orthography, numbers-only and shuffled-word
floors, language-identification confusions and an offline router between thinking and
translation are exploratory.

## Design

**Data.** AfriMGSM (`masakhane/afrimgsm`, test split): 250 grade-school math problems,
human-translated from English MGSM into 17 African languages and French, plus the
English originals. Items are parallel across
languages. Core languages: Amharic, Oromo, Hausa, Swahili and Yoruba, which span two
families (Afro-Asiatic, Niger-Congo) and five branches. FLORES+ sentences provide a
language-identification control on text unrelated to math.

**Models.**

| Id | Repository | Role |
|---|---|---|
| `qwen3-8b` | `Qwen/Qwen3-8B` | main model (all conditions) |
| `qwen3-1.7b`, `qwen3-4b`, `qwen3-14b`, `qwen3-32b` | `Qwen/Qwen3-*` | size sweep |
| `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | multilingual base of the pair (H4) |
| `sunflower-qwen3.5-9b` | `Sunbird/Sunflower-Qwen3.5-9B` | the same base after African-language training (H4) |
| — | `facebook/nllb-200-3.3B` | machine translation into English |

Revisions are pinned in `configs/models.lock.yaml` (`python -m fastslow pin-models`).

**Thinking levels.** *Off*: the chat template's thinking switch is disabled, and four
answers are sampled per item. *Budget forcing* (Muennighoff et al., 2025): the model
reasons until it closes its reasoning block or reaches a token budget. At the budget, the
block is closed for it and the answer is generated in a second pass. Budgets:

* **B50**: the median length of the main model's complete English reasoning traces,
  measured in the same session and rounded to 64 tokens.
* **full**: 12,288 tokens.

**Input conditions** (`fastslow/conditions.py`).

| Condition | Question shown to the model |
|---|---|
| `native` | the AfriMGSM question |
| `tag_correct` / `tag_placebo` / `tag_wrong` | the question preceded by "The following question is written in {language}." / "…in a natural language." / the language the model most often confuses it with |
| `nllb` | NLLB-200 translation into English |
| `selftrans` | the model's own English translation (from the comprehension probe) |
| `numbers` | only the numbers of the question, in order |
| `shuffled` | the question's words in a fixed random order |
| `orthography` | Yoruba without tone marks; Hausa with plain letters in place of hooked letters |

**Probes** (`fastslow/probes.py`), both with thinking off and greedy decoding:

* **Comprehension**: the model translates the question into English. The translation is
  scored against the human English MGSM question with chrF++, COMET-22 and number transfer.
* **Identification**: the model picks the language from 23 options. The pick is scored
  from the next-token probabilities of the option letters, and the option order is shuffled
  per item. A free-text answer is also recorded.

**Automatic data checks** (`fastslow/checks.py`) flag items whose language (GlotLID),
numbers or length disagree with the English original. Results are reported with and
without flagged items.

## Repository layout

```
configs/
  experiment.yaml       jobs, conditions, language groups, derived values, analysis settings
  models.yaml           model repositories and decoding parameters
fastslow/
  session.py            multi-GPU scheduler: dependencies, priorities, resume, periodic upload
  tasks.py              job runner: generation, probes, translation, derived budgets and tags
  generation.py         thinking off and two-pass budget forcing
  probes.py             comprehension and identification probes
  conditions.py         input transformations
  backends/             vLLM (GPU), Transformers (CPU dry run), deterministic mock (tests)
  metrics.py checks.py  chrF++, number transfer, COMET-22; data-quality flags
  analysis/             hypothesis tests, exploratory analyses, router, tables, figures
scripts/                environment setup and the one-command session
tests/                  unit tests and an end-to-end run on synthetic fixtures
```

## Reproducing the results

### 1. Generation (GPU)

The full configuration is designed to run in one session on two 48 GB GPUs, taking about a
day. Jobs with `gpus: 2` (Qwen3-32B, tensor-parallel) need two GPUs; the others use one each.

```bash
export HF_TOKEN=...                    # FLORES+ is gated: accept its terms on the Hub first
bash scripts/setup_gpu.sh              # environment, vLLM for the installed driver, model downloads
SYNC_REPO=<user>/afri-fastslow-results bash scripts/run_session.sh
```

`run_session.sh` first runs every job on three items per language (`--smoke`), which checks
chat templates, answer parsing, identification scoring and memory. It then runs the full
session, excluding any model that failed the smoke check. The scheduler:

* runs jobs in dependency order on free GPUs, by tier;
* writes results after every chunk and resumes interrupted tasks exactly, so a rerun of the
  same command continues where it stopped;
* with `--max-hours`, does not start jobs projected to finish after the limit;
* with `--sync-repo`, uploads `results/` to a private Hugging Face dataset every 30 minutes
  and at the end.

Individual commands:

```bash
python -m fastslow session --config configs/experiment.yaml --gpus 0,1 [--smoke] [--max-hours H]
python -m fastslow smoke-check --results results/smoke
python -m fastslow comet --results results/main          # COMET-22 (separate environment, GPU recommended)
```

### 2. Analysis (CPU)

```bash
bash scripts/setup_analysis.sh
source .venv-analysis/bin/activate
python -m fastslow check-data
python -m fastslow analyze --results results/main --out outputs/main
```

This writes `outputs/main/RESULTS.md` (summary of all tests), `results.json` (every
estimate, interval and p-value), `tables/` (CSV and LaTeX) and `figures/` (PDF and PNG).

### 3. Checks without a GPU

```bash
pip install -e ".[analysis,dev]"
pytest                                               # unit tests + full session on synthetic data (mock backend)
pip install torch transformers sentencepiece
python -m fastslow dry-run --model Qwen/Qwen3-0.6B   # every job on CPU with a small real model and NLLB-600M
```

The end-to-end test runs the real `configs/experiment.yaml` with a deterministic mock
model on synthetic fixtures. It covers scheduling, derived budgets and tags, resume after
interruption, and the complete analysis. The mock's accuracies are synthetic and mean nothing.

## Results layout

```
results/main/
  <model>/<task>.jsonl     one row per generation, probe output or translation
  nllb/forward.jsonl       NLLB translations (and roundtrip.jsonl)
  derived/budgets.json     B50 and the data it was computed from
  derived/wrong_tags.json  wrong-language tag per language and the rule that chose it
  metrics/comet.jsonl      COMET-22 scores
  checks/data_flags.jsonl  automatic item checks
  _jobs/<job>.json         status, timings, revision and thinking-switch check per job
  _session/                manifest (versions, GPUs, commit), event log, logs, smoke report
```

Generation rows record the prompt condition, format, thinking level, budget, sample index,
parsed answer, parse method, correctness and token counts. They also record whether the
reasoning was cut at the budget, whether the answer was truncated, the mean answer
log-probability where requested, and the full output text.

## Reproducibility

* Seeds are derived from the config seed and the item, sample and pass, so every
  generation is reproducible given the same hardware and library versions.
* Model and NLLB revisions are pinned; library versions, GPU types and the git commit are
  written to `_session/manifest.json`.
* Decoding follows the Qwen3 model card (thinking: T 0.6, top-p 0.95, top-k 20; off:
  T 0.7, top-p 0.8, top-k 20), held constant across models.
* Derived values (B50, wrong-language tags) are computed by rule from earlier outputs and
  stored with their inputs.

## Licenses

Code: Apache-2.0. AfriMGSM: Apache-2.0. FLORES+: CC BY-SA 4.0. Qwen3 and Qwen3.5 models:
Apache-2.0. NLLB-200: CC BY-NC 4.0. COMET-22 (`Unbabel/wmt22-comet-da`): Apache-2.0.
GlotLID: Apache-2.0. Sunflower: see its model card.

## Citation

See `CITATION.cff`.
