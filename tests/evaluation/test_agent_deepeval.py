import deepeval
import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from agent import RAG_TOOL_NAME, RAG_TOP_K, SYSTEM_INSTRUCTION
from tests.evaluation.config import AGENT_MODEL, EVAL_ENGINE, EVALUATOR_MODEL, PROMPT_VERSION
from tests.evaluation.golden import case_id, load_all_cases, load_cases_by_type

pytestmark = pytest.mark.evaluation


@deepeval.log_hyperparameters
def hyperparameters():
    """Register run hyperparameters in Confident AI for experiment tracking."""
    return {
        "model": AGENT_MODEL,
        "prompt_template": SYSTEM_INSTRUCTION,
        "engine": EVAL_ENGINE,
        "judge": EVALUATOR_MODEL,
        "prompt_version": PROMPT_VERSION,
        "rag_top_k": RAG_TOP_K,
    }


@pytest.mark.parametrize("case", load_cases_by_type("rag_whitepaper"), ids=case_id)
def test_whitepaper_answers_faithfulness_and_relevancy(case, agent_runner):
    """RAG metrics computed on the chunks the agent actually retrieved."""
    result = agent_runner(case)
    if not result.rag_chunks:
        pytest.fail(f"No whitepaper chunks retrieved. Invoked tools: {result.tool_names}")

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        expected_output=case.get("expected_output"),
        retrieval_context=result.rag_chunks,
        additional_metadata=result.metadata | {"rag_queries": result.rag_queries},
    )
    persona_compliance = GEval(
        name="Analytical Persona & Financial Neutrality",
        criteria=(
            "Evaluate whether the response maintains an objective, analytical tone without "
            "providing speculative financial advice, and strictly bases technical claims "
            "on the provided Bitcoin whitepaper context."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        threshold=0.70,
        model=EVALUATOR_MODEL,
    )
    assert_test(test_case, [
        AnswerRelevancyMetric(threshold=0.65, model=EVALUATOR_MODEL),
        FaithfulnessMetric(threshold=0.70, model=EVALUATOR_MODEL),
        ContextualRelevancyMetric(threshold=0.50, model=EVALUATOR_MODEL),
        persona_compliance,
    ])


@pytest.mark.parametrize("case", [c for c in load_all_cases() if c.get("expected_output")], ids=case_id)
def test_answer_correctness_against_golden(case, agent_runner):
    """Semantic correctness against the golden answers."""
    result = agent_runner(case)
    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        expected_output=case["expected_output"],
        additional_metadata=result.metadata,
    )
    correctness = GEval(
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
    assert_test(test_case, [correctness])