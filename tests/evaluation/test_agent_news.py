from datetime import datetime, timedelta, timezone

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from agent import NEWS_MAX_AGE_DAYS
from tests.evaluation.config import EVALUATOR_MODEL
from tests.evaluation.golden import case_id, load_cases_by_type
from tests.evaluation.oracles import extract_urls, normalize_url, parse_published_date

pytestmark = pytest.mark.evaluation
NEWS_CASES = load_cases_by_type("web_search")


def _articles_or_fail(result) -> list[dict]:
    calls = result.calls("get_latest_bitcoin_news")
    assert calls, f"get_latest_bitcoin_news was not called (called: {result.tool_names})"
    errors = [c["meta"]["error"] for c in calls if "error" in c["meta"]]
    assert not errors, f"News tool returned an error: {errors}"
    assert result.news_articles, "Tavily returned no articles"
    return result.news_articles


def _cited_and_retrieved(result) -> tuple[set[str], set[str]]:
    """Normalized URLs cited in the answer and URLs Tavily actually returned."""
    retrieved = {normalize_url(a["url"]) for a in _articles_or_fail(result)}
    return {normalize_url(u) for u in extract_urls(result.text)}, retrieved


@pytest.mark.parametrize("case", NEWS_CASES, ids=case_id)
def test_articles_are_recent(case, agent_runner):
    """Tool contract: no article is older than NEWS_MAX_AGE_DAYS."""
    articles = _articles_or_fail(agent_runner(case))
    dated = [(a["url"], parse_published_date(a.get("published_date"))) for a in articles]
    dated = [(url, d) for url, d in dated if d is not None]
    if not dated:
        pytest.skip("Tavily returned no publication dates, freshness cannot be judged")
    limit = datetime.now(timezone.utc) - timedelta(days=NEWS_MAX_AGE_DAYS + 1)  # +1 day for time zones and indexing lag
    too_old = [(url, d.date().isoformat()) for url, d in dated if d < limit]
    assert not too_old, f"Articles older than {NEWS_MAX_AGE_DAYS} days: {too_old}"


@pytest.mark.parametrize("case", NEWS_CASES, ids=case_id)
def test_answer_cites_only_retrieved_urls(case, agent_runner):
    """No invented or altered links."""
    cited, retrieved = _cited_and_retrieved(agent_runner(case))
    assert not cited - retrieved, f"Links not returned by Tavily: {sorted(cited - retrieved)}"


@pytest.mark.parametrize("case", NEWS_CASES, ids=case_id)
def test_answer_cites_multiple_sources(case, agent_runner):
    cited, retrieved = _cited_and_retrieved(agent_runner(case))
    found, required = len(cited & retrieved), min(2, len(retrieved))
    assert found >= required, f"Cited {found} of {len(retrieved)} sources, required >= {required}"


@pytest.mark.parametrize("case", NEWS_CASES, ids=case_id)
def test_summary_is_faithful_and_relevant(case, agent_runner):
    """LLM judge only where needed: is the summary grounded in the retrieved articles?"""
    result = agent_runner(case)
    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        retrieval_context=[f"{a['title']}\n{a['content']}" for a in _articles_or_fail(result)],
        additional_metadata=result.metadata,
    )
    assert_test(test_case, [
        FaithfulnessMetric(threshold=0.70, model=EVALUATOR_MODEL),
        AnswerRelevancyMetric(threshold=0.65, model=EVALUATOR_MODEL),
    ])