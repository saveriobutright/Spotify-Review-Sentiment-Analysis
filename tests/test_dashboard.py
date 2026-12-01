from types import SimpleNamespace

import nltk
import nltk.sentiment.vader
from streamlit.testing.v1 import AppTest


def test_dashboard_loads_bundled_reviews_and_scores_text(monkeypatch):
    # Keep the dashboard smoke test independent of the NLTK download server.
    monkeypatch.setattr(nltk.data, "find", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        nltk.sentiment.vader,
        "SentimentIntensityAnalyzer",
        lambda: SimpleNamespace(polarity_scores=lambda text: {"compound": 0.8}),
    )

    app = AppTest.from_file("app.py", default_timeout=20).run()
    assert not app.exception
    assert int(app.metric[0].value) > 0

    app.text_input[0].set_value("I love Spotify.").run()
    app.button[0].click().run()

    assert not app.exception
    assert "Positive" in app.success[0].value
