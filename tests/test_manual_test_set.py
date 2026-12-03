from collections import Counter

from manual_test_set import DEFAULT_PATH, DEPENDS, LEGITIMATE, PHISHING, SUSPICIOUS, load_manual_tests, outcome


def test_file_parses_all_entries():
    tests = load_manual_tests(DEFAULT_PATH)
    expectations = Counter(expected for _, expected, _ in tests)
    assert len(tests) == 30
    assert expectations["Legitimate"] == 13
    assert expectations["Phishing"] == 14
    assert expectations["Suspicious"] == 1
    assert expectations["Depends on context"] == 2


def test_entries_carry_their_section_name():
    tests = load_manual_tests(DEFAULT_PATH)
    sections = {url: section for section, _, url in tests}
    assert sections["https://www.google.com"] == "Legitimate URLs"
    assert sections["https://amazon.in.attacker.example/login"].startswith("Tricky URLs")


def test_outcome_scoring_rules():
    assert outcome("Legitimate", LEGITIMATE) == "met"
    assert outcome("Legitimate", PHISHING) == "missed"
    assert outcome("Suspicious", SUSPICIOUS) == "met"
    assert outcome("Suspicious", PHISHING) == "met"
    assert outcome("Suspicious", LEGITIMATE) == "missed"
    assert outcome(DEPENDS, PHISHING) == "not scored"
