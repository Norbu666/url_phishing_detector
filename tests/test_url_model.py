import pandas as pd
import pytest

from url_features import FEATURES
from url_model import (CAUTION_GRID, DEFAULT_CAUTION_THRESHOLD, LEGITIMATE, PHISHING, SUSPICIOUS,
                       augment_legitimate_training_urls, build_model, code_signature,
                       explain_url, feature_names, predict_urls, train_url_model, verdicts)
from url_rules import load_allowlist


@pytest.fixture(scope="module")
def tiny_model():
    """Linear model fit on a small synthetic set with clearly separated URL patterns."""
    urls = pd.Series([f"https://site{i}.example/page" for i in range(60)]
                     + [f"http://login-verify{i}.example/account/update" for i in range(60)])
    labels = pd.Series([0] * 60 + [1] * 60)
    return build_model().fit(urls, labels)


def test_verdict_zones():
    assert verdicts([0.9, 0.4, 0.1], caution_threshold=0.2) == [PHISHING, SUSPICIOUS, LEGITIMATE]


def test_caution_grid_stays_below_phishing_threshold():
    assert CAUTION_GRID[0] == 0.05
    assert max(CAUTION_GRID) == 0.45


def test_augmentation_only_expands_legitimate_rows():
    urls = pd.Series(["https://site-a.example", "http://phish.example/login", "https://site-b.example"])
    labels = pd.Series([0, 1, 0])
    augmented_urls, augmented_labels = augment_legitimate_training_urls(urls, labels)
    # 2 legitimate rows x BENIGN_VARIANTS_PER_URL variants + 3 original rows
    assert len(augmented_urls) == 3 + 2 * 3
    assert len(augmented_labels) == len(augmented_urls)
    variants = [u for u in augmented_urls
                if u.startswith("https://site-a.example/") or u.startswith("https://site-b.example/")]
    assert len(variants) == 6
    assert int(augmented_labels.iloc[-1]) == 0


def test_augmentation_sampling_is_reproducible():
    urls = pd.Series(["https://site-a.example", "https://site-b.example", "https://site-c.example"])
    labels = pd.Series([0, 0, 0])
    first = augment_legitimate_training_urls(urls, labels)[0].tolist()
    second = augment_legitimate_training_urls(urls, labels)[0].tolist()
    assert first == second


def test_pipeline_separates_tiny_patterns(tiny_model):
    assert tiny_model.predict_proba(["https://site7.example/page"])[0, 1] < 0.5
    assert tiny_model.predict_proba(["http://login-verify-new.example/account/update"])[0, 1] > 0.5


def test_feature_names_align_with_coefficients(tiny_model):
    names = feature_names(tiny_model)
    coefficients = tiny_model.named_steps["classifier"].coef_[0]
    assert len(names) == len(coefficients)
    assert names[-len(FEATURES):] == FEATURES


def test_explain_url_returns_ordered_shares(tiny_model):
    toward_phishing, toward_legitimate, intercept = explain_url(
        tiny_model, "http://login-verify-new.example/account/update", top_n=5)
    assert toward_phishing["share"].is_monotonic_decreasing
    assert len(toward_phishing) <= 5
    assert (toward_legitimate["share"] <= 0).all()
    assert isinstance(intercept, float)


def test_predict_urls_applies_allowlist_rule(tiny_model):
    table = predict_urls(tiny_model, ["https://github.com/x", "http://unknown.example/a"],
                         DEFAULT_CAUTION_THRESHOLD, load_allowlist())
    assert table.iloc[0]["verdict"] == LEGITIMATE
    assert table.iloc[0]["decided by"] == "allow-list"
    assert table.iloc[1]["decided by"] == "model"


def test_predict_urls_requires_at_least_one_url(tiny_model):
    with pytest.raises(ValueError):
        predict_urls(tiny_model, [], DEFAULT_CAUTION_THRESHOLD)


def _write_tiny_dataset(tmp_path, rows_per_class=120):
    """Synthetic CSV with the two columns load_url_data needs (URL, Domain, label)."""
    rows = []
    for i in range(rows_per_class):
        rows.append({"URL": f"https://site{i}.example/page", "Domain": f"site{i}.example", "label": 1})
        rows.append({"URL": f"http://login-verify{i}.example/account/update",
                     "Domain": f"login-verify{i}.example", "label": 0})
    path = tmp_path / "tiny.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_train_url_model_end_to_end(tmp_path):
    bundle = train_url_model(_write_tiny_dataset(tmp_path))
    assert {"model", "metrics", "metrics_with_rules", "rule_stats", "rule_changes",
            "predictions_with_rules", "test_urls", "y_test", "predictions", "probabilities",
            "phishing_threshold", "caution_threshold", "caution_metrics", "info"} <= set(bundle)
    assert set(bundle["rule_stats"]) == {"allow-list", "look-alike rule"}
    assert 0.05 <= bundle["caution_threshold"] < 0.5
    assert bundle["info"]["code_signature"] == code_signature()
    assert len(bundle["test_urls"]) == bundle["metrics"]["test_rows"]
