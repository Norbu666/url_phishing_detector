from url_rules import ALLOW_LIST, LEGITIMATE, LOOK_ALIKE, PHISHING, embeds_allowlisted_domain, is_allowlisted, load_allowlist, rule_verdict


def test_load_allowlist_strips_www_and_comments():
    allow = load_allowlist()
    assert "google.com" in allow
    assert "github.com" in allow
    assert "www.google.com" not in allow      # www. is folded into the bare domain
    assert "accounts.google.com" in allow     # explicit subdomain entry survives
    assert "# search" not in allow


def test_is_allowlisted_bare_and_www_only():
    allow = {"example.com"}
    assert is_allowlisted("example.com", allow)
    assert is_allowlisted("www.example.com", allow)
    assert not is_allowlisted("sub.example.com", allow)
    assert not is_allowlisted("example.com.evil.test", allow)
    assert not is_allowlisted("", allow)


def test_embeds_allowlisted_domain_lookalike_vs_country_variant():
    allow = load_allowlist()
    assert embeds_allowlisted_domain("github.com.evil.example", allow)
    assert embeds_allowlisted_domain("www.github.com.evil.example", allow)
    assert not embeds_allowlisted_domain("google.com.br", allow)       # one extra label = country variant
    assert not embeds_allowlisted_domain("sites.google.com", allow)    # subdomain, not a look-alike
    assert not embeds_allowlisted_domain("github.com", allow)


def test_rule_verdict_cases():
    allow = load_allowlist()
    assert rule_verdict("https://github.com/anthropics", allow) == (LEGITIMATE, ALLOW_LIST)
    assert rule_verdict("https://www.amazon.in:443/products", allow) == (LEGITIMATE, ALLOW_LIST)
    assert rule_verdict("https://github.com.evil.example", allow) == (PHISHING, LOOK_ALIKE)
    assert rule_verdict("https://subdomain.google.com", allow) == (None, None)
    assert rule_verdict("https://sites.google.com/view/page", allow) == (None, None)
    assert rule_verdict("", allow) == (None, None)
