# tests/evaluation/test_agent_deepeval.py
import json
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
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
    """Verify that agent answers to whitepaper questions are relevant and faithful to retrieved contexts."""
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

    # 3. Define metrics with acceptable production thresholds
    relevancy_metric = AnswerRelevancyMetric(threshold=0.7, model=judge_llm)
    faithfulness_metric = FaithfulnessMetric(threshold=0.7, model=judge_llm)

    assert_test(test_case, [relevancy_metric, faithfulness_metric])