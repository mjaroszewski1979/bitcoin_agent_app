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
from agent import search_bitcoin_whitepaper
from tests.evaluation.golden import load_all_cases, load_cases_by_type, case_id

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
# 1. RAG EVALUATION (Static Ground Truth - Bitcoin Whitepaper)
# =========================================================

@pytest.mark.parametrize("case", load_cases_by_type("rag_whitepaper"), ids=case_id)
def test_whitepaper_answers_faithfulness_and_relevancy(case, agent_runner):
    """Evaluate RAG pipeline: retrieval relevance, factual faithfulness, answer quality, and persona compliance."""
    user_query = case["input"]
    
    # 1. Fetch retrieved context chunks from Supabase RAG tool
    raw_context = search_bitcoin_whitepaper(user_query)
    retrieval_context = [chunk.strip() for chunk in raw_context.split("\n\n") if chunk.strip()]
    
    # 2. Get cached agent execution result
    result = agent_runner(case)
    assert result.engine != "error", result.text

    test_case = LLMTestCase(
        input=user_query,
        actual_output=result.text,
        expected_output=case["expected_output"],
        retrieval_context=retrieval_context
    )

    # 3. Metrics evaluated via independent OpenAI Judge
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
# 2. DYNAMIC LIVE PRICE EVALUATION (CoinGecko API)
# =========================================================

@pytest.mark.parametrize("case", load_cases_by_type("live_price"), ids=case_id)
def test_live_price_response_structure_and_validity(case, agent_runner):
    """Verify dynamic price queries return formatted numeric values with target currency without exact price match."""
    user_query = case["input"]
    result = agent_runner(case)
    assert result.engine != "error", result.text

    test_case = LLMTestCase(
        input=user_query,
        actual_output=result.text
    )

    price_format_geval = GEval(
        name="Dynamic Price Currency and Numeric Integrity",
        criteria=(
            "Assess whether the output clearly states a plausible, positive numeric Bitcoin price "
            "and explicitly references the requested fiat currency (e.g., USD, PLN). "
            "Penalize responses indicating API connection failures or missing numerical values."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.70,
        model=EVALUATOR_MODEL
    )

    assert_test(test_case, [price_format_geval])


# =========================================================
# 3. DYNAMIC NEWS SEARCH EVALUATION (Tavily API)
# =========================================================

@pytest.mark.parametrize("case", load_cases_by_type("web_search"), ids=case_id)
def test_news_response_recency_and_sources(case, agent_runner):
    """Verify dynamic news queries return multi-source summaries containing valid URL citations."""
    user_query = case["input"]
    result = agent_runner(case)
    assert result.engine != "error", result.text

    test_case = LLMTestCase(
        input=user_query,
        actual_output=result.text
    )

    news_quality_geval = GEval(
        name="News Sourcing and Multi-Article Coverage",
        criteria=(
            "Evaluate whether the response provides structured summaries of recent Bitcoin news "
            "and includes explicit source links (URLs or publisher names) as required by system instructions. "
            "Reject empty or generic non-informative summaries."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.70,
        model=EVALUATOR_MODEL
    )

    assert_test(test_case, [news_quality_geval])


# =========================================================
# 4. GROUND TRUTH ALIGNMENT EVALUATION (All Defined Outputs)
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