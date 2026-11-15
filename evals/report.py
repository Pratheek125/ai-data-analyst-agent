"""Turn benchmark result files into Markdown tables.

    python -m evals.report evals/results/*.jsonl
    python -m evals.report run_a.jsonl run_b.jsonl --out evals/results/report.md

Each file is one run (one strategy with one model). The FIRST file is the
baseline that the others are compared against.

Sections:
1. Summary: accuracy with a 95% confidence interval, how often code ran,
   self-correction, LLM calls, tokens, cost, latency.
2. Accuracy by category and by dataset: where each strategy wins or fails.
3. Paired comparison with the baseline (McNemar test): is a difference real?
4. The baseline's wrong answers, for debugging.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from evals.run import EvalRecord
from evals.schema import EVALS_DIR
from evals.stats import mcnemar_exact, percentile, wilson_interval

PRICING_PATH = EVALS_DIR / "pricing.yaml"


def load_run(path: Path) -> list[EvalRecord]:
    return [
        EvalRecord.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_pricing(path: Path = PRICING_PATH) -> dict[str, dict[str, float]]:
    import yaml

    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_label(records: list[EvalRecord], path: Path) -> str:
    if not records:
        return path.stem
    r = records[0]
    return f"{r.strategy} ({r.model})"


def _pct(k: int, n: int) -> str:
    return f"{k / n:.0%}" if n else "–"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _fmt(value: float | None, digits: int = 1, suffix: str = "") -> str:
    return "–" if value is None else f"{value:,.{digits}f}{suffix}"


def cost_usd(records: list[EvalRecord], pricing: dict) -> float | None:
    total = 0.0
    for r in records:
        price = pricing.get(r.model)
        if price is None or r.input_tokens is None or r.output_tokens is None:
            return None
        total += (r.input_tokens * price["input"] + r.output_tokens * price["output"]) / 1e6
    return total


def summary_table(runs: list[tuple[str, list[EvalRecord]]], pricing: dict) -> list[str]:
    lines = [
        "| Run | n | Accuracy (95% CI) | Code ran | Self-corrected | Avg attempts "
        "| Avg LLM calls | Avg tokens in/out | Cost | Latency p50 / p95 | LLM errors |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, recs in runs:
        n = len(recs)
        k = sum(r.correct for r in recs)
        low, high = wilson_interval(k, n)
        corrected = sum(r.attempts > r.steps for r in recs)  # needed at least one retry
        latency = [r.latency_ms / 1000 for r in recs if not r.error]
        cost = cost_usd(recs, pricing)
        lines.append(
            f"| {label} | {n} | **{_pct(k, n)}** ({low:.0%}–{high:.0%}) "
            f"| {_pct(sum(r.ran_ok for r in recs), n)} | {_pct(corrected, n)} "
            f"| {_fmt(_mean([r.attempts for r in recs]))} "
            f"| {_fmt(_mean([r.llm_calls for r in recs]))} "
            f"| {_fmt(_mean([r.input_tokens for r in recs if r.input_tokens is not None]), 0)} / "
            f"{_fmt(_mean([r.output_tokens for r in recs if r.output_tokens is not None]), 0)} "
            f"| {'–' if cost is None else f'${cost:.3f}'} "
            f"| {_fmt(percentile(latency, 50), 1, 's')} / {_fmt(percentile(latency, 95), 1, 's')} "
            f"| {sum(1 for r in recs if r.error)} |"
        )
    return lines


def breakdown_table(runs: list[tuple[str, list[EvalRecord]]], field: str) -> list[str]:
    groups = sorted({getattr(r, field) for _, recs in runs for r in recs})
    lines = [
        f"| {field.title()} | " + " | ".join(label for label, _ in runs) + " |",
        "|---|" + "---|" * len(runs),
    ]
    for group in groups:
        cells = []
        for _, recs in runs:
            subset = [r for r in recs if getattr(r, field) == group]
            k, n = sum(r.correct for r in subset), len(subset)
            cells.append(f"{_pct(k, n)} ({k}/{n})" if n else "–")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    return lines


def paired_table(runs: list[tuple[str, list[EvalRecord]]]) -> list[str]:
    base_label, base = runs[0]
    base_by_id = {r.id: r.correct for r in base}
    lines = [
        f"Compared with **{base_label}** on the questions both runs answered. "
        "p < 0.05 suggests a real difference; larger p-values mean the gap "
        "could easily be chance.",
        "",
        "| Run | Shared | Both right | Only baseline right | Only this right "
        "| Both wrong | McNemar p |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, recs in runs[1:]:
        pairs = [(base_by_id[r.id], r.correct) for r in recs if r.id in base_by_id]
        counts = defaultdict(int)
        for a, b in pairs:
            counts[(a, b)] += 1
        only_base, only_this = counts[(True, False)], counts[(False, True)]
        lines.append(
            f"| {label} | {len(pairs)} | {counts[(True, True)]} | {only_base} | {only_this} "
            f"| {counts[(False, False)]} | {mcnemar_exact(only_base, only_this):.3f} |"
        )
    return lines


def failures(label: str, recs: list[EvalRecord], limit: int = 25) -> list[str]:
    wrong = [r for r in recs if not r.correct]
    lines = [f"{len(wrong)} wrong answers in **{label}**" + (":" if wrong else ".")]
    if wrong:
        lines += ["", "| Question | Category | Why |", "|---|---|---|"]
        for r in wrong[:limit]:
            why = (r.error or r.reason).replace("|", "\\|")[:120]
            lines.append(f"| {r.id} | {r.category} | {why} |")
        if len(wrong) > limit:
            lines.append(f"| … | | {len(wrong) - limit} more |")
    return lines


def build_report(paths: list[Path], pricing: dict | None = None) -> str:
    pricing = load_pricing() if pricing is None else pricing
    runs = [(run_label(recs, p), recs) for p in paths if (recs := load_run(p))]
    if not runs:
        return "No results found."
    meta = runs[0][1][0]
    out = [
        "# Benchmark report",
        "",
        f"Runs: {len(runs)} · baseline: {runs[0][0]} · commit {meta.git_commit}",
        "",
        "## Summary",
        "",
        *summary_table(runs, pricing),
        "",
        "*Code ran*: at least one step's code ran without error. *Self-corrected*: "
        "needed more than one attempt for some step. Metrics count the scored "
        "question only (not the setup turns of follow-up questions).",
        "",
        "## Accuracy by category",
        "",
        *breakdown_table(runs, "category"),
        "",
        "## Accuracy by dataset",
        "",
        *breakdown_table(runs, "dataset"),
    ]
    if len(runs) > 1:
        out += ["", "## Paired comparison", "", *paired_table(runs)]
    out += ["", "## Wrong answers (baseline)", "", *failures(*runs[0])]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarise benchmark result files.")
    parser.add_argument("files", nargs="+", type=Path, help="result .jsonl files; first = baseline")
    parser.add_argument("--out", type=Path, help="also write the Markdown report here")
    args = parser.parse_args(argv)

    report = build_report(args.files)
    print(report)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
