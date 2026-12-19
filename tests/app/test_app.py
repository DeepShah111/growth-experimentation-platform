"""The Streamlit app: every page must render (a) with no artifacts at all, (b) with the repository's real artifacts,
and (c) the decision scorecard must show the right counts and reasons."""
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")


def _run(monkeypatch, art_dir=None):
    if art_dir is not None:
        monkeypatch.setenv("GEP_ARTIFACTS", str(art_dir))
    else:
        monkeypatch.delenv("GEP_ARTIFACTS", raising=False)
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    return at


def _pages(at):
    """Labels of the sidebar navigation buttons, in order (the sidebar is grouped into parts)."""
    return [b.label for b in at.sidebar.button if b.key.startswith("nav_")]


def _go(at, page):
    return next(b for b in at.sidebar.button if b.label == page).click().run()


_TEXT = {"markdown", "code", "text", "caption", "heading", "title", "header", "subheader"}


def _leaves(block):
    """Text shown on the page. Only text elements are read: widgets (buttons, link buttons, sliders) are never touched,
    because reading .value on a widget without a state id raises KeyError in some Streamlit versions."""
    out = []
    for ch in getattr(block, "children", {}).values():
        if getattr(ch, "children", None):
            out += _leaves(ch)
        elif getattr(ch, "type", "") in _TEXT and isinstance(getattr(ch, "value", None), str):
            out.append(ch.value)
    return out


def _walk_pages(at):
    pages = _pages(at)
    assert len(pages) == 16
    for p in pages:
        at = _go(at, p)
        assert not at.exception, (p, at.exception)
        stray = [v for v in _leaves(at.main) if v.strip("` ") == "None"]      # a one-line `chart(...) if x else missing(...)` printed None
        assert not stray, (p, "stray None printed on the page")
    return at, pages


def test_all_pages_render_without_any_artifacts(tmp_path, monkeypatch):
    at, pages = _walk_pages(_run(monkeypatch, tmp_path))
    assert {"Overview", "Decision scorecard", "SQL layer", "Platform validation"} <= set(pages)


def test_sidebar_is_grouped_into_four_parts_plus_limits(monkeypatch, tmp_path):
    at = _run(monkeypatch, tmp_path)
    groups = [m.value for m in at.sidebar.markdown if "gep-group" in m.value]
    for name in ("START HERE", "TRY IT LIVE", "HOW IT", "EVIDENCE", "LIMITS"):
        assert any(name in g for g in groups), name
    assert _pages(at)[0] == "Overview" and _pages(at)[-1] == "Limits & honesty"


@pytest.mark.skipif(not (ROOT / "artifacts" / "scorecard.csv").exists(), reason="repo artifacts not present")
def test_all_pages_and_interactions_render_with_the_real_repo_artifacts(monkeypatch):
    at = _run(monkeypatch)
    at, _ = _walk_pages(at)
    at = _go(at, "SQL layer")
    for q in list(at.selectbox[0].options):                                    # every SQL query choice
        at = at.selectbox[0].set_value(q).run()
        assert not at.exception, (q, at.exception)
    at = _go(at, "Decision scorecard")
    for e in list(at.selectbox[0].options):                                    # every experiment's reasons
        at = at.selectbox[0].set_value(e).run()
        assert not at.exception, (e, at.exception)
    at = _go(at, "Overview")
    assert [m.label for m in at.metric] == ["Caught as untrustworthy", "False wins from daily peeking", "Offer sent to everyone"]


def test_overview_buttons_open_the_right_page_with_the_right_preset(monkeypatch, tmp_path):
    at = _run(monkeypatch, tmp_path)
    at = next(b for b in at.button if b.key == "ov_try_broken").click().run()
    assert at.session_state["page"] == "Analyze an experiment"
    assert at.session_state["an_src"] == "Simulated app (known truth)" and at.session_state["an_exp"] == "exp_006"
    assert not at.exception
    at = _go(at, "Overview")
    at = next(b for b in at.button if b.key == "ov_try_peeking").click().run()
    assert at.session_state["page"] == "Peeking simulator" and not at.exception


def _fake_scorecard(d: Path):
    pd.DataFrame({"experiment": ["exp_001", "exp_006", "exp_008"], "name": ["a", "b", "c"], "primary_metric": ["orders"] * 3,
                  "decision": ["SHIP", "DO NOT TRUST", "ITERATE"], "lift": [0.11, 0.13, 0.07], "ci_low": [0.08, 0.10, 0.04],
                  "ci_high": [0.14, 0.17, 0.10], "p_adj": [1e-12, None, 1e-7], "mde": [0.04, 0.04, 0.036], "srm_p": [0.6, 1e-132, 0.2],
                  "n_treat": [45000, 40000, 50000], "n_ctrl": [45000, 47000, 50000], "net_value": [None, None, -1.29],
                  "reasons": ["lift +11% | overlaps exp_004", "sample ratio mismatch", "real lift | unprofitable"]}).to_csv(d / "scorecard.csv", index=False)


def test_scorecard_page_shows_counts_zero_counts_and_reasons(tmp_path, monkeypatch):
    _fake_scorecard(tmp_path)
    at = _run(monkeypatch, tmp_path)
    at, _ = _walk_pages(at)
    at = _go(at, "Decision scorecard")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["SHIP"] == "1" and metrics["ITERATE"] == "1" and metrics["DO NOT TRUST"] == "1"
    assert metrics["INCONCLUSIVE (underpowered)"] == "0"                           # a decision that does not occur must show 0
    at.selectbox[0].set_value("exp_006").run()
    assert any("sample ratio mismatch" in m.value for m in at.markdown)
    at = _go(at, "Overview")
    assert any(m.label == "Offer sent to everyone" and "-1.29" in m.value for m in at.metric)