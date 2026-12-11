import pytest

from agent import RAG_TOP_K, run_agent
from tests.evaluation.config import AGENT_MODEL, EVAL_ENGINE, EVALUATOR_MODEL, PROMPT_VERSION

ENGINE_SKIPS: set[str] = set()


@pytest.fixture(scope="session")
def agent_runner():
    cache = {}

    def run(case: dict):
        if case["id"] not in cache:  # errors are cached too, so we don't hammer a rate-limited API
            cache[case["id"]] = run_agent(case["input"], engine=EVAL_ENGINE)
        result = cache[case["id"]]
        if result.engine == "error":
            if result.error_transient:
                ENGINE_SKIPS.add(case["id"])
                pytest.skip(f"Engine '{EVAL_ENGINE}' temporarily unavailable: {result.error}")
            pytest.fail(f"Engine '{EVAL_ENGINE}' failed: {result.error}")
        return result

    return run


def pytest_terminal_summary(terminalreporter):
    terminalreporter.section("agent run configuration")
    terminalreporter.write_line(
        f"engine={EVAL_ENGINE} model={AGENT_MODEL} judge={EVALUATOR_MODEL} "
        f"prompt={PROMPT_VERSION} rag_top_k={RAG_TOP_K}"
    )
    if ENGINE_SKIPS:
        terminalreporter.write_line(
            f"WARNING: incomplete run, skipped {len(ENGINE_SKIPS)} case(s): {sorted(ENGINE_SKIPS)}"
        )


def pytest_sessionfinish(session, exitstatus):
    if ENGINE_SKIPS and exitstatus == 0:
        session.exitstatus = 1  # an incomplete run must not be green