import json
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"

def load_all_cases() -> list[dict]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))

def load_cases_by_type(*case_types: str) -> list[dict]:
    return [c for c in load_all_cases() if c["type"] in case_types]

def case_id(case: dict) -> str:
    return case["id"]