# Evaluation benchmark

100 questions over 5 datasets, with known answers, to measure how often the
analyst gets the answer right, and how much it costs, as models, prompts and
strategies change. Design notes: [docs/phase4-walkthrough.md](../docs/phase4-walkthrough.md).

```
questions.yaml       100 questions + reference pandas code (human-written)
expected.json        expected answers, generated from the references
datasets/            public datasets used by the benchmark (+ SOURCES.md)
schema.py            data models, dataset list, fingerprints
scoring.py           is an answer correct? (tolerant of format, strict on values)
build_expected.py    python -m evals.build_expected [--check]
llms.py              OracleLLM (sanity check) and RetryingLLM (throttle + backoff)
run.py               python -m evals.run ...      → results/*.jsonl
report.py, stats.py  python -m evals.report ...   → Markdown tables
pricing.yaml         $ per 1M tokens per model, for cost estimates (fill in yourself)
results/             your runs (git-ignored)
```

## Running it

1. **Sanity check (no API key, ~1 minute).** The oracle answers with the
   reference code, so this must print 100% for every strategy:

   ```bash
   python -m evals.run --strategy all --provider oracle --name oracle
   ```

2. **Smoke test with your real model** (set `LLM_PROVIDER` and the key in `.env`):

   ```bash
   python -m evals.run --strategy agent --limit 10 --min-interval 6 --name smoke
   ```

3. **Full run.** All four strategies, gently paced for free-tier rate limits:

   ```bash
   python -m evals.run --strategy all --min-interval 6
   ```

   If it stops (quota, network, Ctrl-C), run the same command with `--resume`;
   finished questions are skipped. Each answer is saved as soon as it's scored.

4. **Report.** The first file is the baseline:

   ```bash
   python -m evals.report evals/results/*_agent.jsonl evals/results/*_agent-no-plan.jsonl evals/results/*_agent-no-retry.jsonl evals/results/*_single.jsonl --out evals/results/report.md
   ```

## Time and quota

The full agent needs about 3–6 LLM calls per question (plan, code, maybe a
fix, summary); the single-shot pipeline needs 1. A full run of all four
strategies is therefore roughly 1,000–1,500 requests. With `--min-interval 6`
(at most 10 requests per minute) that's a few hours, spread over more than one
day if your free tier has a daily request limit; `--resume` makes that easy.
Check your provider's current limits and adjust `--min-interval`.

Useful filters: `--dataset weather`, `--category multi_step`,
`--ids sales-01,sales-02`, `--limit 20`, `--model <name>` to compare models.

## Strategies

| Strategy | What it measures |
|---|---|
| `agent` | the full Phase 2 agent: planning, self-correction, memory |
| `agent-no-plan` | value of planning (one step per question) |
| `agent-no-retry` | value of self-correction (one attempt per step) |
| `single` | the Phase 1 pipeline: one prompt, one code run, no memory |

## Changing the benchmark

Edit `questions.yaml`, then rebuild and review the printed answers:

```bash
python -m evals.build_expected
```

A test fails while `expected.json` is stale. Every reference must run under
the same safety policy as the agent. Avoid ambiguous questions: name formats
(YYYY-MM), how to treat missing values, and check for ties before using
"highest first" (`ordered: true`).
