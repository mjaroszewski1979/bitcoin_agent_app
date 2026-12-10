import pytest
from agent import run_agent

@pytest.fixture(scope="session")
def agent_runner():
    cache = {}
    def run(case: dict):
        if case["id"] not in cache:
            cache[case["id"]] = run_agent(case["input"])
        return cache[case["id"]]
    return run