"""M0 checks: model cache, usage ledger, offline mode, daily budget, ffmpeg frames, image downscale."""
import pytest

from campaign_agent.config import MEDIA_DIR, Settings
from campaign_agent.media.frames import extract_frames, find_ffmpeg, image_part
from campaign_agent.model.cache import ModelCache, make_key
from campaign_agent.model.client import CachedModel, CacheMiss, FakeBackend, QuotaExhausted
from campaign_agent.model.usage import UsageLedger


def _model(tmp_path, **kw):
    backend = FakeBackend()
    s = Settings(api_key=None, model="fake", rpm=6000, daily_calls=kw.get("daily_calls", 10), offline=kw.get("offline", False))
    return CachedModel(ModelCache(tmp_path / "cache"), UsageLedger(tmp_path / "usage.jsonl"), s, backend), backend


def test_key_is_stable_and_sensitive():
    assert make_key("m", "v1", "p") == make_key("m", "v1", "p")
    assert make_key("m", "v1", "p") != make_key("m", "v2", "p")  # prompt version changes the key
    assert make_key("m", "v1", "p") != make_key("m2", "v1", "p")  # model name changes the key


def test_second_identical_call_is_a_cache_hit(tmp_path):
    model, backend = _model(tmp_path)
    first = model.call("t", "fake", "v1", "hello")
    second = model.call("t", "fake", "v1", "hello")
    assert first == second and backend.calls == 1
    events = model.ledger.events()
    assert [e["cached"] for e in events] == [False, True]
    assert events[1]["input_tokens"] == 0 and events[0]["input_tokens"] > 0


def test_cache_entry_is_never_overwritten(tmp_path):
    cache = ModelCache(tmp_path)
    assert cache.put("ab" + "0" * 62, {"response": 1}) is True
    assert cache.put("ab" + "0" * 62, {"response": 2}) is False
    assert cache.get("ab" + "0" * 62)["response"] == 1


def test_offline_mode_raises_on_miss_but_serves_hits(tmp_path):
    online, _ = _model(tmp_path)
    online.call("t", "fake", "v1", "known")
    offline = CachedModel(online.cache, online.ledger, Settings(None, "fake", 6000, 10, True), FakeBackend())
    assert offline.call("t", "fake", "v1", "known")
    with pytest.raises(CacheMiss):
        offline.call("t", "fake", "v1", "never seen")


def test_daily_budget_stops_live_calls_but_not_cache_hits(tmp_path):
    model, _ = _model(tmp_path, daily_calls=1)
    model.call("t", "fake", "v1", "a")
    with pytest.raises(QuotaExhausted):
        model.call("t", "fake", "v1", "b")
    assert model.call("t", "fake", "v1", "a")  # cached: free, allowed


def test_images_change_the_key(tmp_path):
    model, backend = _model(tmp_path)
    model.call("t", "fake", "v1", "describe", images=[("image/jpeg", b"one")])
    model.call("t", "fake", "v1", "describe", images=[("image/jpeg", b"two")])
    assert backend.calls == 2


@pytest.mark.skipif(find_ffmpeg() is None or next(MEDIA_DIR.rglob("*.mp4"), None) is None, reason="no ffmpeg or no video")
def test_frames_are_jpegs_with_increasing_timestamps_from_zero():
    frames = extract_frames(next(MEDIA_DIR.rglob("*.mp4")))
    assert 1 <= len(frames) <= 16
    assert frames[0].t == 0.0
    assert [f.t for f in frames] == sorted(f.t for f in frames)
    assert all(f.jpeg[:2] == b"\xff\xd8" for f in frames)


def test_image_is_downscaled_to_jpeg():
    jpg = next(MEDIA_DIR.rglob("*.jpg"))
    mime, data = image_part(jpg, max_side=256)
    assert mime == "image/jpeg" and data[:2] == b"\xff\xd8"


class _Err(Exception):
    def __init__(self, code):
        self.code = code


class _FlakyBackend:
    def __init__(self, code, fail_times):
        self.code, self.fail_times, self.calls = code, fail_times, 0

    def generate(self, model, prompt, images, schema):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise _Err(self.code)
        return '{"ok": true}', 3, 2


def test_permanent_errors_are_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    backend = _FlakyBackend(404, fail_times=99)
    model = CachedModel(ModelCache(tmp_path / "c"), UsageLedger(tmp_path / "u.jsonl"), Settings(None, "m", 6000, 10, False), backend)
    with pytest.raises(_Err):
        model.call("t", "m", "v1", "x")
    assert backend.calls == 1  # a 404 means a wrong model name: retrying only wastes time
    assert model.ledger.events()[0]["failed"] is True


def test_rate_limit_errors_are_retried_then_succeed(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    backend = _FlakyBackend(429, fail_times=2)
    model = CachedModel(ModelCache(tmp_path / "c"), UsageLedger(tmp_path / "u.jsonl"), Settings(None, "m", 6000, 10, False), backend)
    assert model.call("t", "m", "v1", "x") == {"ok": True}
    assert backend.calls == 3
