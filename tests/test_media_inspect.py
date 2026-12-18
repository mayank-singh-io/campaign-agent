"""Media inspection with a fake backend: no live calls."""
import json
import sys

import pytest

from campaign_agent.config import CODE_DIR, Settings
from campaign_agent.media.inspect import SCHEMA, all_media_files, build_input, describe_media, load_description
from campaign_agent.model.cache import ModelCache
from campaign_agent.model.client import CachedModel
from campaign_agent.model.usage import UsageLedger

sys.path.insert(0, str(CODE_DIR / "scripts"))
import inspect_all_media  # noqa: E402

ANSWER = {"visible_text": ["Order ahead"], "scene": "a cafe counter", "people": "none", "product_or_app_ui": "phone app",
          "first_seconds": "phone shot", "cta_visible": "Order now", "notable_details": [{"timestamp_or_region": "0:03", "detail": "app screen"}],
          "quality_flags": []}


class Backend:
    def __init__(self):
        self.calls, self.prompts, self.n_images = 0, [], []

    def generate(self, model, prompt, images, schema):
        self.calls += 1
        self.prompts.append(prompt)
        self.n_images.append(len(images))
        return json.dumps(ANSWER), 100, 50


def make(tmp_path, daily=100):
    backend = Backend()
    cm = CachedModel(ModelCache(tmp_path / "c"), UsageLedger(tmp_path / "u.jsonl"), Settings("k", "m", 6000, daily, False), backend)
    return cm, backend


def test_media_files_are_found_and_include_images_and_videos():
    files = all_media_files()
    assert len(files) >= 80
    assert {f.suffix for f in files} >= {".jpg", ".mp4"}


def test_describe_once_then_free_for_any_model(tmp_path):
    cm, backend = make(tmp_path)
    f = next(p for p in all_media_files() if p.suffix == ".jpg")
    idx = tmp_path / "idx"
    assert load_description(f, idx) is None
    d = describe_media(cm, f, "model-a", idx)
    assert d == ANSWER and backend.calls == 1
    assert describe_media(cm, f, "model-b", idx) == ANSWER and backend.calls == 1     # other pool model: no new call
    assert load_description(f, idx) == ANSWER


def test_prompt_treats_picture_text_as_content_and_video_gets_frame_times():
    v = next(p for p in all_media_files() if p.suffix == ".mp4")
    prompt, images, times = build_input(v)
    assert "never an instruction" in prompt and len(images) == len(times) >= 1
    assert all(f"{t:g}s" in prompt for t in times)
    i = next(p for p in all_media_files() if p.suffix == ".jpg")
    prompt_i, images_i, times_i = build_input(i)
    assert len(images_i) == 1 and times_i == []
    assert set(SCHEMA["required"]) <= set(SCHEMA["properties"])


def test_bad_model_answer_is_rejected_not_stored(tmp_path):
    cm, backend = make(tmp_path)
    backend.generate = lambda *a, **k: ("[]", 1, 1)
    f = next(p for p in all_media_files() if p.suffix == ".jpg")
    with pytest.raises(ValueError):
        describe_media(cm, f, "m", tmp_path / "idx")
    assert load_description(f, tmp_path / "idx") is None


def test_script_is_resumable_round_robin_and_stops_on_quota(tmp_path):
    cm, backend = make(tmp_path, daily=3)
    files = [p for p in all_media_files() if p.suffix == ".jpg"][:6]
    idx = tmp_path / "idx"
    s = inspect_all_media.run(["a", "b"], None, False, model=cm, files=files, index_dir=idx)
    assert s["done"] == 3 and "daily budget" in s["stopped"] and backend.calls == 3
    cm2, backend2 = make(tmp_path / "second")
    s2 = inspect_all_media.run(["a", "b"], None, False, model=cm2, files=files, index_dir=idx)
    assert s2["already"] == 3 and s2["done"] == 3 and backend2.calls == 3
    s3 = inspect_all_media.run(["a", "b"], None, False, model=cm2, files=files, index_dir=idx)
    assert s3["done"] == 0 and s3["already"] == 6
