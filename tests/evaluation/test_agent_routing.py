import pytest
from deepeval import assert_test
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall

from tests.evaluation.golden import case_id, load_all_cases

pytestmark = pytest.mark.evaluation


@pytest.mark.parametrize("case", load_all_cases(), ids=case_id)
def test_tool_routing(case, agent_runner):
    result = agent_runner(case)
    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.text,
        tools_called=[
            ToolCall(name=c["name"], input_parameters=c["args"], output=c["output"])
            for c in result.tool_calls
        ],
        expected_tools=[ToolCall(name=n) for n in case["expected_tools"]],
        additional_metadata=result.metadata,
    )
    # Routing is either right or wrong, hence threshold 1.0
    assert_test(test_case, [ToolCorrectnessMetric(threshold=1.0)])
    # The metric ignores extra calls, so also require that no other tool was used
    assert set(result.tool_names) == set(case["expected_tools"]), f"Called: {result.tool_names}"