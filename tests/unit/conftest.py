import pytest

import agent


@pytest.fixture
def fake_engine(monkeypatch):
    """Replace an engine with a canned reply or error; returns the histories it received."""
    def install(name, reply="ok", error=None):
        seen = []

        def generate(history):
            seen.append(list(history))
            if error:
                raise error
            return reply

        monkeypatch.setattr(agent.ENGINES[name], "generate", generate)
        return seen

    return install