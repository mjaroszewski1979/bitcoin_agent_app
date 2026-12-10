import pytest
from deepeval import assert_test
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall

from tests.evaluation.golden import load_all_cases, case_id

pytestmark = pytest.mark.evaluation
CASES = load_all_cases()


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_tool_routing(case, agent_runner):
    result = agent_runner(case)
    assert result.engine != "error", result.text

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        tools_called=[
            ToolCall(name=c["name"], input_parameters=c["args"], output=c["output"])
            for c in result.tool_calls
        ],
        expected_tools=[ToolCall(name=n) for n in case["expected_tools"]],
    )
    # Routing jest poprawny albo nie – dlatego próg 1.0, bez "rozmytych" ocen
    assert_test(test_case, [ToolCorrectnessMetric(threshold=1.0)])


def _args_match(actual: dict, expected: dict) -> bool:
    return all(str(actual.get(k, "")).lower() == str(v).lower() for k, v in expected.items())


@pytest.mark.parametrize("case", [c for c in CASES if c.get("expected_args")], ids=case_id)
def test_tool_arguments(case, agent_runner):
    result = agent_runner(case)
    calls = [c for c in result.tool_calls if c["name"] == case["expected_tools"][0]]
    assert calls, f"Agent nie wywołał {case['expected_tools'][0]}"
    assert _args_match(calls[0]["args"], case["expected_args"]), calls[0]["args"]