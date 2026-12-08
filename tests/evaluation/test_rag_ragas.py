# tests/evaluation/test_rag_ragas.py
import os
import json
import pytest
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_google_genai import ChatGoogleGenerativeAI
from agent import create_agent_chat, search_bitcoin_whitepaper

def test_rag_pipeline_quality_with_ragas():
    """Evaluate whitepaper retrieval-augmented generation pipeline using Ragas standard metrics."""
    with open("tests/evaluation/golden_dataset.json", "r", encoding="utf-8") as f:
        all_cases = json.load(f)

    rag_cases = [c for c in all_cases if c["type"] == "rag_whitepaper"]
    
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for case in rag_cases:
        query = case["input"]
        questions.append(query)
        ground_truths.append(case["expected_output"])
        
        # Execute RAG retrieval and agent response
        raw_context = search_bitcoin_whitepaper(query)
        contexts.append([raw_context])
        answers.append(create_agent_chat(query))

    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    })

    # Configure Gemini as evaluator LLM in LangChain
    evaluator_llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.0
    )

    # Execute evaluation on standard Ragas metrics
    results = evaluate(
        dataset=eval_dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=evaluator_llm
    )

    print("\n--- RAGAS EVALUATION METRICS REPORT ---")
    print(results)

    # Quality Gate assertions
    assert results["faithfulness"] >= 0.70, f"Faithfulness below threshold: {results['faithfulness']}"
    assert results["answer_relevancy"] >= 0.70, f"Answer relevancy below threshold: {results['answer_relevancy']}"