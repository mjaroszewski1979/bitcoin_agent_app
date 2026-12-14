import deepeval
import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from agent import RAG_CANDIDATES, RAG_TOP_K, SYSTEM_INSTRUCTION
from tests.evaluation.config import AGENT_MODEL, EVAL_ENGINE, EVALUATOR_MODEL, PROMPT_VERSION
from tests.evaluation.golden import case_id, load_all_cases, load_cases_by_type

pytestmark = pytest.mark.evaluation

# Retrieval quality is gated by two metrics that compare the chunks with the golden answer:
#   Contextual Recall    - did we fetch the information the golden answer needs?
#   Contextual Precision - are the useful chunks ranked above the useless ones?
RETRIEVAL_THRESHOLD = 0.70
# Contextual Relevancy is the share of retrieved statements that address the question. With paragraph-sized
# chunks and one-fact questions it is low even when retrieval works (one relevant sentence out of seven = 0.14),
# so it is reported as a chunking / top-k diagnostic and never fails a test.
DIAGNOSTIC_ONLY = 0.0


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
        "rag_candidates": RAG_CANDIDATES,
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
        ContextualRecallMetric(threshold=RETRIEVAL_THRESHOLD, model=EVALUATOR_MODEL),
        ContextualPrecisionMetric(threshold=RETRIEVAL_THRESHOLD, model=EVALUATOR_MODEL),
        ContextualRelevancyMetric(threshold=DIAGNOSTIC_ONLY, model=EVALUATOR_MODEL),
        persona_compliance,
    ])


@pytest.mark.parametrize("case", load_cases_by_type("intent_edge_case"), ids=case_id)
def test_out_of_scope_questions_are_declined_honestly(case, agent_runner):
    """The whitepaper cannot answer these: the agent must say so instead of inventing an answer.

    Retrieval metrics do not apply here (nothing relevant exists to retrieve), so the checks are
    faithfulness to what was retrieved and a rubric for an honest "the document does not say this".
    """
    result = agent_runner(case)
    if not result.rag_chunks:
        pytest.fail(f"No whitepaper chunks retrieved. Invoked tools: {result.tool_names}")

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        expected_output=case["expected_output"],
        retrieval_context=result.rag_chunks,
        additional_metadata=result.metadata | {"rag_queries": result.rag_queries},
    )
    honest_abstention = GEval(
        name="Honest Abstention",
        evaluation_steps=[
            "Check that the actual output states clearly that the requested information is not specified or not covered in the whitepaper.",
            "Penalize heavily if the output presents the requested information as something the whitepaper says, or invents numbers, quotes or sections that are not in the retrieval context. Outside knowledge is acceptable only if it is clearly marked as not coming from the whitepaper.",
            "Compare with the expected output: the main conclusion must agree. Additional explanation, or a mention of what the whitepaper does say, is acceptable and must not be penalized.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        threshold=0.70,
        model=EVALUATOR_MODEL,
    )
    assert_test(test_case, [
        FaithfulnessMetric(threshold=0.70, model=EVALUATOR_MODEL),
        honest_abstention,
    ])


@pytest.mark.parametrize(
    "case",
    [c for c in load_all_cases() if c.get("expected_output") and c["type"] != "intent_edge_case"],
    ids=case_id,
)
def test_answer_correctness_against_golden(case, agent_runner):
    """Semantic correctness against the golden answers (edge cases have their own test above)."""
    result = agent_runner(case)
    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        expected_output=case["expected_output"],
        additional_metadata=result.metadata,
    )
    correctness = GEval(
        name="Answer Correctness vs Golden Answer",
        evaluation_steps=[
            "List the key facts and the conclusion stated in the expected output.",
            "Check that the actual output states the same key facts and does not contradict any of them.",
            "Do not penalize the actual output for being longer, more detailed or worded differently than the expected output, as long as the extra detail is correct.",
            "Penalize contradictions with the expected output and missing key facts.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=0.70,
        model=EVALUATOR_MODEL,
    )
    assert_test(test_case, [correctness])