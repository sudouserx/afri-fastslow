# Who gets to think slowly? A one-day fast/slow test on African languages

This is a smoke test for the Deep Learning Indaba 2027 submission. One open model
with a thinking on/off switch (default **Qwen3-8B**) answers every AfriMGSM test
question (250 per language) three ways:

| Mode | Thinking | Samples | Why |
|---|---|---|---|
| `fast` | off | 1 (greedy) | the System 1 answer; its log-prob is a free router signal |
| `fast_samples` | off | 5 | self-consistency agreement: a second router signal, plus a maj@5 baseline |
| `slow` | on | 1 | the System 2 answer |

The analysis answers three questions:

- **RQ1:** Does thinking help equally in every language? This uses a paired difference-in-differences against English, which works because AfriMGSM items are parallel translations.
- **RQ2:** Are router confidence signals (log-prob, agreement) equally reliable across languages? A router tuned on English is applied unchanged to the other languages.
- **RQ3:** What does thinking cost per language, in tokens and in dollars on the rented GPU?

Default languages: English, Amharic, Oromo, Hausa, Swahili, Yoruba. Amharic (Ge'ez
script) and Oromo (Latin script) give an Ethiopian contrast in script and
tokenizer cost. Use `LANGS=all` to run all 19.

## 1. Which GPU to rent (from the AGH Cloud offers)

| Purpose | Offer | Price | Notes |
|---|---|---|---|
| Debug the pipeline (optional) | 1x A4000 16 GB, oslo-norway-1 | $0.22/h | Use `MODEL=Qwen/Qwen3-4B` with the small-context flags below |
| **Main run (recommended)** | **1x RTX6000Ada 48 GB, kansascity-usa-1** | **$1.08/h** | Qwen3-8B in bf16 with plenty of room for long thinking traces |
| Backup if the above is taken | 1x L40 48 GB, desmoines-usa-1 | $1.30/h | Same class of card |
| Optional scale-up to 32B | 2x A6000 96 GB, wichita / desmoines | $1.54/h | `MODEL=Qwen/Qwen3-32B TP=2 GPU_PRICE=1.5434` |

Skip the 8x A100 / 8x RTX5090 offers; this experiment doesn't need them.
A 24 GB card (1x RTX6000, $1.00/h) works for 8B, but leaves little memory for
long traces, so it runs slower.

**Time and cost (estimate):** for 6 languages × 250 questions on the
RTX6000Ada, expect roughly **1–2 hours, about $1.50–3**. Thinking traces in
low-resource languages may be longer than this guess. The smoke test prints a
projection for the full run from measured speed, so check it before you leave
the run going.

## 2. Run it on the GPU VM

```bash
git clone https://github.com/sudouserx/afri-fastslow.git && cd afri-fastslow
bash scripts/setup.sh          # venv + vLLM + GPU check + tests (~5 min)
tmux new -s exp                # so the run survives an SSH disconnect
bash scripts/run_all.sh        # smoke test -> full run -> analysis -> results-qwen3-8b.tgz
```

Detach from tmux with `Ctrl-b d` and reattach with `tmux attach -t exp`. If
tmux isn't installed: `nohup bash scripts/run_all.sh > run.log 2>&1 &`.

The run **resumes**: if it stops, run the same command again and finished
questions are skipped.

**Getting results back to your laptop:** use
`scp user@vm:~/afri-fastslow/results-qwen3-8b.tgz .`, or commit
`results/qwen3-8b/analysis/` from the VM. Stop the VM when you're done; billing is hourly.

### Debug run on the cheap A4000 (optional)

```bash
MODEL=Qwen/Qwen3-4B TAG=debug-4b \
EXTRA="--limit 10 --max_model_len 8192 --max_tokens_slow 6144" SMOKE=0 \
bash scripts/run_all.sh
```

### Other models

Any model whose chat template accepts `enable_thinking` works. The runner warns
if the switch is ignored. A second model size, e.g. `MODEL=Qwen/Qwen3-14B` on
the same RTX6000Ada, makes the paper much stronger: it shows whether the gaps
you find hold up as the model grows.

## 3. What you get (`results/<tag>/analysis/`)

- `REPORT.md`: auto-generated headlines plus all tables. **Start here.**
- `per_language.csv`: fast/slow accuracy, Δ with 95% bootstrap CI, Δ minus English Δ with CI, items fixed or broken by thinking, McNemar p, token costs, truncation, tokenizer fertility, $ per 1k questions.
- `router.csv`: AUROC and calibration (ECE) of each router signal, plus escalation rate, error recall and accuracy recovered under an English-tuned threshold.
- `per_item.csv`: one row per (language, question) for error analysis.
- `fig1_accuracy.png`, `fig2_tokens.png`, `fig3_routing.png`, `fig4_fertility.png`.
- `generations/*.jsonl` (one level up) holds every raw output, including thinking traces.

## 4. How to read it (go / no-go for the abstract)

| If you see… | Lead the paper with… |
|---|---|
| Δ minus English Δ has a CI excluding 0 for ≥1 language, or slow *breaks* many fast-correct answers in some language | **RQ1:** "thinking does not help equally" / overthinking in low-resource languages |
| Thinking costs ≥1.5× more tokens in some language for a similar or smaller gain | **RQ3:** the "token tax" on thinking |
| Error recall or AUROC of the English-tuned router drops in some language | **RQ2:** routing equity (routers under-escalate in low-resource languages) |
| All flat | Still reportable. Add a second model or all 19 languages before deciding. |

Before trusting a number, read 5–10 raw generations per language. Check that the
`\boxed{}` answer was parsed correctly and whether truncated traces are stuck in
repetition loops. Another quick follow-up: which language does the model think in
for Amharic questions? (Run language ID on the traces in `generations/slow.jsonl`.)

## 5. On your laptop (no GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt
pytest                                                   # parser, stats, mock end-to-end
python run_experiment.py --backend mock --dataset_path tests/fixtures/afrimgsm --out_dir results/mock
python analyze.py --run_dir results/mock                 # shows the report format (numbers are fake)
python fertility.py                                      # tokenizer cost per language, 5 tokenizers
```

## Troubleshooting

- **CUDA out of memory:** lower `--gpu_mem 0.85`, or reduce `--max_model_len` together with `--max_tokens_slow` (keep at least 1024 tokens of gap between them). Pass these through `EXTRA="..."`.
- **Many truncated slow answers** (REPORT warns above 2%): raise `--max_tokens_slow` and `--max_model_len` together, e.g. `EXTRA="--max_tokens_slow 24576 --max_model_len 28672"`. Qwen3-8B supports 32k context.
- **vLLM / driver mismatch** (`CUDA driver version is insufficient`): `setup.sh` reads the driver's CUDA version from `nvidia-smi`. It installs the latest vLLM on CUDA 13 drivers and `vllm==0.11.0` (CUDA 12.8) on older ones. To force a version: `VLLM_SPEC="vllm==0.11.0" bash scripts/setup.sh`.
- **Slow model download:** the files land in `.hf_cache/`. Qwen3-8B is about 16 GB.

## Files

```
run_experiment.py   generation (vLLM or mock), resumable JSONL output
analyze.py          tables, figures, REPORT.md (CPU)
fertility.py        tokenizer cost across tokenizers (CPU)
fastslow/           data loading, prompts, answer parsing, backends, stats
scripts/            setup.sh, run_all.sh
tests/              pytest + a small synthetic AfriMGSM-format fixture
```

Data: [AfriMGSM](https://huggingface.co/datasets/masakhane/afrimgsm) (Apache-2.0), part of IrokoBench.
