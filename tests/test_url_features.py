from url_features import FEATURES, URLNumericFeatures, extract_features, features_dataframe, host_of, normalize_url


def test_normalize_url_adds_scheme_and_strips_spaces():
    assert normalize_url("  example.com/login ") == "https://example.com/login"
    assert normalize_url("http://a.example") == "http://a.example"
    assert normalize_url("") == ""
    assert normalize_url(None) == ""


def test_extract_features_counts():
    row = extract_features("https://www.google.com/search?q=test")
    assert row["is_https"] == 1
    assert row["host_length"] == len("www.google.com")
    assert row["n_dots"] == 2
    assert row["n_host_labels"] == 3
    assert row["n_subdomains"] == 1
    assert row["n_query_params"] == 1
    assert row["is_ip"] == 0


def test_extract_features_ip_host():
    row = extract_features("http://192.0.2.10/login")
    assert row["is_ip"] == 1
    assert row["host_digit_ratio"] > 0
    assert row["has_port"] == 0


def test_extract_features_at_sign_hides_real_host():
    row = extract_features("https://google.com@attacker.example")
    assert row["has_at"] == 1
    assert host_of("https://google.com@attacker.example") == "attacker.example"


def test_extract_features_malformed_url_returns_every_feature():
    # invalid port -> ValueError inside urlparse; the extractor must still return all columns
    row = extract_features("http://bad.example:99999/")
    assert set(row) == set(FEATURES)


def test_features_dataframe_keeps_column_order():
    frame = features_dataframe(["https://a.example", "http://user:pass@b.example:8080/x"])
    assert list(frame.columns) == FEATURES
    assert len(frame) == 2
    assert frame.to_numpy(dtype=float).shape == (2, len(FEATURES))


def test_url_numeric_features_transform_shape():
    matrix = URLNumericFeatures().fit_transform(["https://a.example/x", "http://1.2.3.4/y"])
    assert matrix.shape == (2, len(FEATURES))
