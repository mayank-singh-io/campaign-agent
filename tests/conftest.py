import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `campaign_agent` importable from the project root

from campaign_agent.config import DATASET_DIR  # noqa: E402

# test modules and single tests that read the dataset directly (not through the `store` fixture)
DATASET_MODULES = {"test_media_inspect", "test_prompt_hygiene"}
DATASET_TESTS = {"test_image_is_downscaled_to_jpeg", "test_dataset_is_opened_read_only"}
HAVE_DATASET = (DATASET_DIR / "marketing_requests.csv").is_file()
NEEDS_DATASET_REASON = "needs the official challenge dataset: set ORCHESTRATE_DATASET_DIR to your clone's dataset/ folder (it is not part of this repo)"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests that read the official dataset are skipped, with a reason, when it is not available (for example in CI). Everything else still runs."""
    if HAVE_DATASET:
        return
    for item in items:
        if "store" in getattr(item, "fixturenames", ()) or item.module.__name__ in DATASET_MODULES or item.name in DATASET_TESTS:
            item.add_marker(pytest.mark.skip(reason=NEEDS_DATASET_REASON))


