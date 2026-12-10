from datetime import datetime, timedelta, timezone

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from agent import NEWS_MAX_AGE_DAYS
from tests.evaluation.golden import load_cases_by_type, case_id
from tests.evaluation.oracles import extract_urls, normalize_url, parse_published_date

pytestmark = pytest.mark.evaluation
EVALUATOR_MODEL = "gpt-4o-mini"
NEWS_CASES = load_cases_by_type("web_search")


def _articles_or_fail(result) -> list[dict]:
    calls = result.calls("get_latest_bitcoin_news")
    assert calls, f"Agent nie wywołał get_latest_bitcoin_news (wywołane: {[c['name'] for c in result.tool_calls]})"
    errors = [c["meta"]["error"] for c in calls if "error" in c["meta"]]
    assert not errors, f"Narzędzie newsów zwróciło błąd: {errors}"
    assert result.news_articles, "Tavily nie zwrócił żadnych artykułów"
    return result.news_articles


@pytest.mark.parametrize("case", NEWS_CASES, ids=case_id)
def test_articles_are_recent(case, agent_runner):
    """Kontrakt narzędzia: artykuły nie są starsze niż NEWS_MAX_AGE_DAYS."""
    articles = _articles_or_fail(agent_runner(case))
    dated = [(a, parse_published_date(a.get("published_date"))) for a in articles]
    dated = [(a, d) for a, d in dated if d is not None]
    if not dated:
        pytest.skip("Tavily nie zwrócił dat publikacji - brak podstaw do oceny świeżości")
    limit = datetime.now(timezone.utc) - timedelta(days=NEWS_MAX_AGE_DAYS + 1)  # +1 dzień zapasu (strefy, opóźnienie indeksu)
    too_old = [(a["url"], d.date().isoformat()) for a, d in dated if d < limit]
    assert not too_old, f"Artykuły starsze niż {NEWS_MAX_AGE_DAYS} dni: {too_old}"


@pytest.mark.parametrize("case", NEWS_CASES, ids=case_id)
def test_answer_cites_only_retrieved_urls(case, agent_runner):
    """Brak zmyślonych lub zmodyfikowanych linków: każdy URL w odpowiedzi pochodzi z wyników Tavily."""
    result = agent_runner(case)
    allowed = {normalize_url(a["url"]) for a in _articles_or_fail(result)}
    cited = {normalize_url(u) for u in extract_urls(result.text)}
    invented = cited - allowed
    assert not invented, f"Linki spoza wyników Tavily: {sorted(invented)}"


@pytest.mark.parametrize("case", NEWS_CASES, ids=case_id)
def test_answer_cites_multiple_sources(case, agent_runner):
    result = agent_runner(case)
    allowed = {normalize_url(a["url"]) for a in _articles_or_fail(result)}
    cited = {normalize_url(u) for u in extract_urls(result.text)} & allowed
    required = min(2, len(allowed))
    assert len(cited) >= required, f"Zacytowano {len(cited)} z {len(allowed)} źródeł, wymagane >= {required}"


@pytest.mark.parametrize("case", NEWS_CASES, ids=case_id)
def test_summary_is_faithful_and_relevant(case, agent_runner):
    """LLM-judge tylko tam, gdzie potrzebny: czy streszczenie opiera się na pobranych artykułach."""
    result = agent_runner(case)
    articles = _articles_or_fail(result)
    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        retrieval_context=[f"{a['title']}\n{a['content']}" for a in articles],
        additional_metadata={"engine": result.engine},
    )
    assert_test(test_case, [
        FaithfulnessMetric(threshold=0.70, model=EVALUATOR_MODEL),
        AnswerRelevancyMetric(threshold=0.65, model=EVALUATOR_MODEL),
    ])