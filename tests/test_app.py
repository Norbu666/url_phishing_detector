from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def _app():
    # generous timeout: the first run on a machine trains the model (~1 min)
    return AppTest.from_file(str(APP), default_timeout=600)


def test_app_renders_three_tabs_without_exception():
    at = _app().run()
    assert not at.exception
    assert len(at.tabs) == 3


def test_check_url_tab_shows_verdict_and_reasons():
    at = _app().run()
    at.text_input[0].set_value("https://github.com/anthropics")
    at.button[0].click().run()
    assert not at.exception
    assert any("Likely Legitimate" in element.value for element in at.success)
    assert any("allow-list rule made this call" in element.value for element in at.caption)
    assert any(element.label == "Phishing Probability" for element in at.metric)


def test_bulk_tab_scores_multiple_urls():
    at = _app().run()
    at.text_area[0].set_value("https://github.com\nhttp://192.0.2.10/login")
    at.button[1].click().run()
    assert not at.exception
    assert any("2 URL(s) checked" in element.value for element in at.caption)
    assert len(at.download_button) >= 1
