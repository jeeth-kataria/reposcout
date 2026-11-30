from pathlib import Path

import pytest
from conftest import GitMinirepo


def test_demo_serves_page_and_returns_cited_rankings(
    minirepo_git: GitMinirepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gradio = pytest.importorskip("gradio")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from demo import __main__ as demo

    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(demo, "DEFAULT_CACHE", tmp_path / "index")
    app = gradio.mount_gradio_app(FastAPI(), demo.create_app(), path="/")
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "Locate code" in page.text

    root, first, _ = minirepo_git
    html, trace = demo.replay(str(root), first, demo.EXAMPLE, "bm25")
    assert "postbag/rates.py::RateCard.rate_band" in html
    assert "postbag/rates.py:" in html
    assert "def rate_band" in html
    assert "No model tool calls" in trace
