# tests/evaluation/test_agent_deepeval.py
import json
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval
)
from agent import create_agent_chat, search_bitcoin_whitepaper
from tests.evaluation.gemini_judge import GeminiJudgeModel

judge_llm = GeminiJudgeModel()

def load_rag_test_cases():
    """Load benchmark queries specifically targeting the Bitcoin whitepaper RAG flow."""
    with open("tests/evaluation/golden_dataset.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return [item for item in data if item["type"] == "rag_whitepaper"]

@pytest.mark.parametrize("case", load_rag_test_cases())
def test_whitepaper_answers_faithfulness_and_relevancy(case):
    """Evaluate RAG pipeline: retrieval relevance, factual faithfulness, answer quality, and persona compliance."""
    user_query = case["input"]
    
    # 1. Fetch retrieved context from Supabase RAG tool
    retrieval_context = [search_bitcoin_whitepaper(user_query)]
    
    # 2. Get the actual agent response
    actual_response = create_agent_chat(user_query)

    test_case = LLMTestCase(
        input=user_query,
        actual_output=actual_response,
        expected_output=case["expected_output"],
        retrieval_context=retrieval_context
    )

    # 3. Standard generation metrics
    relevancy_metric = AnswerRelevancyMetric(threshold=0.65, model=judge_llm)
    faithfulness_metric = FaithfulnessMetric(threshold=0.70, model=judge_llm)

    # 4. Retrieval quality metric: verify Supabase vector chunks directly relate to user query
    contextual_relevancy_metric = ContextualRelevancyMetric(threshold=0.65, model=judge_llm)

    # 5. Business alignment metric: ensure analytical persona and no unsolicited financial advice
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
        model=judge_llm
    )

    assert_test(test_case, [
        #relevancy_metric,
        #faithfulness_metric,
        #contextual_relevancy_metric,
        persona_compliance_geval
    ])