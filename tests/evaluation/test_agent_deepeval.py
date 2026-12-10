# tests/evaluation/test_agent_deepeval.py
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval
)
from agent import RAG_TOOL_NAME
from tests.evaluation.golden import (
    load_all_cases,
    load_cases_by_type,
    load_cases_expecting_tool,
    case_id
)

pytestmark = pytest.mark.evaluation

EVALUATOR_MODEL = "gpt-4o-mini"


def make_correctness_metric() -> GEval:
    """Create fresh GEval instance per test execution to prevent state leakage."""
    return GEval(
        name="Answer Correctness vs Golden Answer",
        criteria=(
            "Compare the actual output with the expected output. The actual output must convey "
            "the same key facts and conclusion. Different wording and additional correct detail "
            "are acceptable; contradictions or missing key concepts must be penalized."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=0.70,
        model=EVALUATOR_MODEL,
    )


# =========================================================
# 1. RAG EVALUATION (Instrumented Ground Truth - Bitcoin Whitepaper)
# =========================================================

@pytest.mark.parametrize("case", load_cases_expecting_tool(RAG_TOOL_NAME), ids=case_id)
def test_whitepaper_answers_faithfulness_and_relevancy(case, agent_runner):
    """Evaluate RAG pipeline using actual chunks retrieved by the agent rather than isolated search."""
    result = agent_runner(case)
    assert result.engine != "error", result.text

    # Extract raw chunks captured in tool trace
    retrieval_context = result.rag_chunks
    if not retrieval_context:
        pytest.fail(
            "Agent failed to retrieve whitepaper chunks (RAG tool not called or returned empty/error). "
            f"Invoked tools: {[c['name'] for c in result.tool_calls]}"
        )

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        expected_output=case.get("expected_output"),
        retrieval_context=retrieval_context,
        additional_metadata={"engine": result.engine, "rag_queries": result.rag_queries},
    )

    # Standard RAG generation and retrieval metrics
    relevancy_metric = AnswerRelevancyMetric(threshold=0.65, model=EVALUATOR_MODEL)
    faithfulness_metric = FaithfulnessMetric(threshold=0.70, model=EVALUATOR_MODEL)
    contextual_relevancy_metric = ContextualRelevancyMetric(threshold=0.65, model=EVALUATOR_MODEL)

    persona_compliance_geval = GEval(
        name="Analytical Persona & Financial Neutrality",
        criteria=(
            "Evaluate whether the response maintains an objective, analytical tone without "
            "providing speculative financial advice, and strictly bases technical claims "
            "on the provided Bitcoin whitepaper context."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT
        ],
        threshold=0.70,
        model=EVALUATOR_MODEL
    )

    assert_test(test_case, [
        relevancy_metric,
        faithfulness_metric,
        contextual_relevancy_metric,
        persona_compliance_geval
    ])


# =========================================================
# 2. GROUND TRUTH ALIGNMENT EVALUATION (All Defined Outputs)
# =========================================================

@pytest.mark.parametrize("case", [c for c in load_all_cases() if c.get("expected_output")], ids=case_id)
def test_answer_correctness_against_golden(case, agent_runner):
    """Evaluate semantic correctness against golden truth answers across static and edge cases."""
    result = agent_runner(case)
    assert result.engine != "error", result.text

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        expected_output=case["expected_output"],
    )

    assert_test(test_case, [make_correctness_metric()])