"""Regression coverage for the 20 owner-reported legacy failures."""
from pathlib import Path
import shutil
import pytest
from lifelm_v02_week_3.inference import app
from lifelm_v02_week_3.inference.load_model import resolve_tokenizer_path, file_sha256, TOKENIZER_SHA256


def test_packaged_tokenizer_is_authenticated():
    assert file_sha256(resolve_tokenizer_path()) == TOKENIZER_SHA256


@pytest.mark.parametrize("relative", ["lifelm_v02_week_3/data/tokenizer.json", "FCL05_R5_FINAL_RESULTS/fcl04-production/context-fixed-data/tokenizer.json", "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"])
def test_original_and_packaged_layouts(tmp_path, relative):
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    shutil.copyfile(resolve_tokenizer_path(), path)
    assert resolve_tokenizer_path(tmp_path) == path


def test_missing_and_corrupt_tokenizer_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_tokenizer_path(tmp_path)
    old = tmp_path / "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"
    old.parent.mkdir(parents=True)
    shutil.copyfile(resolve_tokenizer_path(), old)
    current = old.parent.parent / "tokenizer.json"
    current.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_tokenizer_path(tmp_path)


def test_provider_late_binding_and_local_model_consistency(monkeypatch):
    session = app.create_app()
    monkeypatch.setattr(app, "_operator_threads", lambda *args: None)
    first, second = object(), object()
    monkeypatch.setattr(app, "_assets", lambda config: first)
    assert session._get_assets(session.config) is first
    monkeypatch.setattr(app, "_assets", lambda config: second)
    with session._local_model() as assets:
        assert assets is second
    explicit = app.LifeLMApplication(asset_provider=lambda config: first, knowledge_enabled=False)
    assert explicit._get_assets(explicit.config) is first
    with explicit._local_model() as assets:
        assert assets is first
    assert session._request_lock.acquire(blocking=False)
    session._request_lock.release()
    assert app.MODEL_SLOT.acquire(blocking=False)
    app.MODEL_SLOT.release()
