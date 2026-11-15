"""Run the benchmark: ask every question, score the answer, save one JSON line each.

    python -m evals.run --strategy agent                 # LLM from .env
    python -m evals.run --strategy all --min-interval 4  # all 4 strategies, gentle on free tiers
    python -m evals.run --strategy agent --provider oracle   # sanity check: must be 100%
    python -m evals.run --strategy agent --dataset sales --limit 5   # quick smoke test

Strategies (the comparisons the project wants to make):
    agent            full Phase 2 agent: planning + self-correction + memory
    agent-no-plan    one step per question (AGENT_ENABLE_PLANNING=false)
    agent-no-retry   no self-correction (AGENT_MAX_ATTEMPTS=1)
    single           Phase 1 single-shot pipeline (no plan, no retry, no memory, no summary)

Results go to evals/results/<run name>.jsonl, one record per question, then
`python -m evals.report` turns one or more result files into tables.

The runner calls the services directly (no HTTP), exactly as the Phase 1 docs
promised: the service layer is reusable without the web server.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from app.agent.artifacts import ArtifactStore
from app.agent.loop import AgentConfig, AgentService
from app.agent.memory import ConversationStore
from app.agent.prompts import PROMPT_VERSION as AGENT_PROMPT_VERSION
from app.config import Settings
from app.data.store import DatasetStore
from app.executor.sandbox import create_executor
from app.llm import FakeLLMClient, LLMClient, LLMError, create_llm_client
from app.models import AgentResponse, AskResponse, ResultPayload
from app.prompts.code_generation import PROMPT_VERSION as SINGLE_PROMPT_VERSION
from app.services.analyst import AnalystService
from evals.llms import OracleLLM, RetryingLLM
from evals.schema import (
    DATASETS,
    EVALS_DIR,
    PROJECT_ROOT,
    BenchmarkItem,
    Expected,
    load_expected,
    load_questions,
)
from evals.scoring import score

RESULTS_DIR = EVALS_DIR / "results"
STRATEGIES = ["agent", "agent-no-plan", "agent-no-retry", "single"]


class EvalRecord(BaseModel):
    """One question's outcome. Metrics cover the scored (final) question only;
    setup turns of follow-up items are asked but not counted."""

    id: str
    dataset: str
    category: str
    strategy: str
    provider: str
    model: str
    prompt_version: str
    git_commit: str
    correct: bool
    reason: str
    result_kind: str | None
    ran_ok: bool  # some code ran successfully
    steps: int
    attempts: int
    blocked: int  # attempts rejected by the safety policy
    llm_calls: int
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    error: str | None = None  # LLM/provider failure, if the question couldn't be asked
    summary: str = ""
    code: str = ""


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


# ---------------------------------------------------------------------------
# Asking one question with one strategy
# ---------------------------------------------------------------------------


class Runner:
    def __init__(self, llm: LLMClient, settings: Settings, strategy: str, workdir: Path) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}; choose from {STRATEGIES}")
        self.llm = llm
        self.strategy = strategy
        self.store = DatasetStore(workdir / "uploads")
        executor = create_executor(settings)
        config = AgentConfig.from_settings(settings)
        if strategy == "agent-no-plan":
            config = dataclasses.replace(config, enable_planning=False)
        elif strategy == "agent-no-retry":
            config = dataclasses.replace(config, max_attempts=1)
        self.agent = AgentService(
            llm=llm,
            store=self.store,
            executor=executor,
            conversations=ConversationStore(),
            artifacts=ArtifactStore(self.store.base_dir),
            config=config,
        )
        self.single = AnalystService(llm=llm, store=self.store, executor=executor)
        self.dataset_ids = {
            name: self.store.save_csv(Path(rel).name, (PROJECT_ROOT / rel).read_bytes()).dataset_id
            for name, rel in DATASETS.items()
        }
        self.prompt_version = (
            SINGLE_PROMPT_VERSION if strategy == "single" else AGENT_PROMPT_VERSION
        )
        self.commit = git_commit()

    def ask(self, item: BenchmarkItem, expected: Expected) -> EvalRecord:
        dataset_id = self.dataset_ids[item.dataset]
        base = dict(
            id=item.id,
            dataset=item.dataset,
            category=item.category,
            strategy=self.strategy,
            provider=self.llm.provider,
            model=self.llm.model,
            prompt_version=self.prompt_version,
            git_commit=self.commit,
        )
        start = time.perf_counter()
        try:
            if self.strategy == "single":
                response: AgentResponse | AskResponse = self.single.ask(dataset_id, item.question)
            else:
                conversation_id = None
                for turn in item.setup:  # earlier questions build the conversation memory
                    conversation_id = self.agent.ask(
                        dataset_id, turn.question, conversation_id
                    ).conversation_id
                response = self.agent.ask(dataset_id, item.question, conversation_id)
        except LLMError as exc:
            return EvalRecord(
                **base,
                correct=False,
                reason="LLM error",
                result_kind=None,
                ran_ok=False,
                steps=0,
                attempts=0,
                blocked=0,
                llm_calls=0,
                input_tokens=None,
                output_tokens=None,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=str(exc)[:500],
            )

        result, metrics = _extract(response)
        verdict = score(item, expected, result)
        return EvalRecord(
            **base,
            **metrics,
            correct=verdict.correct,
            reason=verdict.reason,
            result_kind=result.kind if result is not None else None,
            latency_ms=round(response.total_latency_ms, 1),
        )


def _extract(response: AgentResponse | AskResponse) -> tuple[ResultPayload | None, dict]:
    """The final result and cost metrics, for either pipeline."""
    if isinstance(response, AskResponse):
        execution = response.execution
        return (execution.result if execution.success else None), dict(
            ran_ok=execution.success,
            steps=1,
            attempts=1,
            blocked=int(execution.blocked),
            llm_calls=1,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            summary="",
            code=response.code[:2000],
        )

    done = [s for s in response.steps if s.status == "succeeded"]
    chosen = done[-1].attempts[done[-1].chosen_attempt - 1] if done else None  # type: ignore[operator]
    all_attempts = [a for s in response.steps for a in s.attempts]
    return (chosen.execution.result if chosen else None), dict(
        ran_ok=response.success,
        steps=len(response.steps),
        attempts=len(all_attempts),
        blocked=sum(a.execution.blocked for a in all_attempts),
        llm_calls=response.llm_calls,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        summary=response.summary[:500],
        code=chosen.code[:2000] if chosen else "",
    )


# ---------------------------------------------------------------------------
# Running many questions
# ---------------------------------------------------------------------------


def run_benchmark(
    runner: Runner,
    items: list[BenchmarkItem],
    expected: dict[str, Expected],
    out_path: Path,
    resume: bool = False,
    progress: Callable[[str], None] = print,
) -> list[EvalRecord]:
    """Ask each item, appending a JSON line per answer (so a crash loses nothing)."""
    done: set[str] = set()
    if out_path.exists():
        if not resume:
            raise FileExistsError(f"{out_path} exists; pass --resume to continue it")
        done = {
            json.loads(line)["id"]
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[EvalRecord] = []
    todo = [i for i in items if i.id not in done]
    correct = 0
    with out_path.open("a", encoding="utf-8") as out:
        for n, item in enumerate(todo, start=1):
            record = runner.ask(item, expected[item.id])
            out.write(record.model_dump_json() + "\n")
            out.flush()
            records.append(record)
            correct += record.correct
            mark = "✓" if record.correct else ("!" if record.error else "✗")
            progress(
                f"{mark} {item.id:14} {record.latency_ms / 1000:5.1f}s  "
                f"[{correct}/{n} correct]  {'' if record.correct else record.reason[:70]}"
            )
    return records


def make_llm(provider: str | None, model: str | None, settings: Settings, items) -> LLMClient:
    if provider == "oracle":
        return OracleLLM(items)
    if provider == "fake":
        return FakeLLMClient()
    overrides = {}
    if provider:
        overrides["llm_provider"] = provider
    if model:
        overrides["llm_model"] = model
    return create_llm_client(settings.model_copy(update=overrides))


def select(items: list[BenchmarkItem], args: argparse.Namespace) -> list[BenchmarkItem]:
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i.id in wanted]
    if args.dataset:
        items = [i for i in items if i.dataset == args.dataset]
    if args.category:
        items = [i for i in items if i.category == args.category]
    return items[: args.limit] if args.limit else items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation benchmark.")
    parser.add_argument("--strategy", default="agent", choices=[*STRATEGIES, "all"])
    parser.add_argument("--provider", help="override LLM_PROVIDER (also: oracle, fake)")
    parser.add_argument("--model", help="override LLM_MODEL")
    parser.add_argument("--ids", help="comma-separated question ids")
    parser.add_argument("--dataset", choices=list(DATASETS))
    parser.add_argument("--category")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--name", help="run name (default: date_provider-model_strategy)")
    parser.add_argument("--resume", action="store_true", help="continue an existing run file")
    parser.add_argument(
        "--min-interval", type=float, default=0.0, help="seconds between LLM calls (rate limits)"
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        help="exit with an error if any strategy's accuracy (0-1) is below this (for CI)",
    )
    args = parser.parse_args(argv)

    settings = Settings()  # reads .env, like the app
    items = select(load_questions(), args)
    expected = load_expected()
    if not items:
        print("No questions selected.")
        return 1

    strategies = STRATEGIES if args.strategy == "all" else [args.strategy]
    llm = make_llm(args.provider, args.model, settings, load_questions())
    if args.provider not in ("oracle", "fake"):
        llm = RetryingLLM(llm, min_interval=args.min_interval)

    stamp = datetime.now(UTC).strftime("%Y%m%d")
    failed = False
    for strategy in strategies:
        name = args.name or f"{stamp}_{llm.provider}-{llm.model}_{strategy}"
        if args.name and len(strategies) > 1:
            name = f"{args.name}_{strategy}"
        out_path = RESULTS_DIR / f"{name.replace('/', '-')}.jsonl"
        print(f"\n=== {strategy}: {len(items)} questions with {llm.provider}/{llm.model} ===")
        print(f"→ {out_path.relative_to(PROJECT_ROOT)}")
        with tempfile.TemporaryDirectory() as tmp:
            runner = Runner(llm, settings, strategy, Path(tmp))
            records = run_benchmark(runner, items, expected, out_path, resume=args.resume)
        if records:
            accuracy = sum(r.correct for r in records) / len(records)
            print(f"{strategy}: {accuracy:.1%} correct on {len(records)} new answers")
            if args.fail_under is not None and accuracy < args.fail_under:
                print(f"FAILED: {strategy} is below --fail-under {args.fail_under:.0%}")
                failed = True
    print("\nNext: python -m evals.report evals/results/<files>.jsonl")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
