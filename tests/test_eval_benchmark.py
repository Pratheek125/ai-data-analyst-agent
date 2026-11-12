"""Benchmark integrity: the questions and expected answers stay consistent."""

from collections import Counter

from app.security.code_policy import check_code
from evals.build_expected import stale_items
from evals.schema import DATASETS, PROJECT_ROOT, load_expected, load_questions


def test_benchmark_has_100_questions_20_per_dataset() -> None:
    items = load_questions()
    assert len(items) == 100
    assert Counter(i.dataset for i in items) == dict.fromkeys(DATASETS, 20)


def test_every_category_is_covered() -> None:
    counts = Counter(i.category for i in load_questions())
    assert counts["unanswerable"] == 5
    assert counts["multi_step"] >= 8
    assert counts["follow_up"] >= 5
    assert len(counts) == 9


def test_datasets_exist_and_have_sources() -> None:
    for path in DATASETS.values():
        assert (PROJECT_ROOT / path).exists()
    assert (PROJECT_ROOT / "evals/datasets/SOURCES.md").exists()


def test_expected_answers_are_up_to_date() -> None:
    # Fails if a question, its reference or a dataset changed without rebuilding:
    #   python -m evals.build_expected
    assert stale_items() == []
    assert set(load_expected()) == {i.id for i in load_questions()}


def test_reference_solutions_pass_the_safety_policy() -> None:
    for item in load_questions():
        for code in [item.reference, *(t.reference for t in item.setup)]:
            if code:
                assert check_code(code) == [], item.id
