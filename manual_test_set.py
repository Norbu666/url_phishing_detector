"""Manual test set loader - turns trusted_domains.txt into an automated check.

trusted_domains.txt lists URLs with their expected verdicts, grouped in three
sections. This module parses the file so train.py and the app can score the
model against it.

File format (tab-separated, sections separated by blank lines):

    1. Legitimate URLs              <- section header: "N. Title"
    Expected: Legitimate            <- default expectation for the section
    No.	URL
    1	https://www.google.com

    3. Tricky URLs (important!)
    No.	URL	Expected              <- a third column overrides the section default
    1	https://amazon.in.attacker.example/login	Phishing
"""
import re
from pathlib import Path

# The four expectation values the file uses, and how each one is scored:
# "Legitimate" / "Phishing" must be predicted exactly; "Suspicious" counts as
# met when the URL is flagged as phishing or lands in the suspicious zone;
# "Depends on context" is not scored.
# (The first three are spelled exactly like the model's verdict labels.)
LEGITIMATE = "Legitimate"
PHISHING = "Phishing"
SUSPICIOUS = "Suspicious"
DEPENDS = "Depends on context"

DEFAULT_PATH = Path(__file__).parent / "trusted_domains.txt"

_SECTION = re.compile(r"^\d+\.\s+(.+)$")            # "1. Legitimate URLs"
_EXPECTED = re.compile(r"^Expected:\s*(.+)$", re.I)  # "Expected: Phishing"
_ROW = re.compile(r"^(\d+)\s*\t\s*(.+?)\s*(?:\t\s*(.+))?\s*$")  # "1<TAB>url<TAB>expected"


def load_manual_tests(path=DEFAULT_PATH):
    """Read the file and return a list of (section, expected, url) tuples."""
    tests = []
    section, expected = "", ""
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue                               # blank line: section boundary

        header = _SECTION.match(line)
        if header and "\t" not in line and not header.group(1).lower().startswith(("http", "www")):
            section, expected = header.group(1).strip(), ""   # new section starts
            continue

        if _EXPECTED.match(line):
            expected = _EXPECTED.match(line).group(1).strip()
            continue

        row = _ROW.match(raw_line)
        if not row or not row.group(2).lower().startswith(("http", "www", "ftp")):
            continue                               # skips the "No. URL" header row and notes

        tests.append((section, (row.group(3) or expected).strip(), row.group(2)))
    return tests


def outcome(expected, verdict):
    """Compare an expectation from the file with one of the model's verdict labels.

    verdict is "Phishing", "Suspicious" or "Legitimate" (see url_model.verdicts).
    """
    if expected == DEPENDS:
        return "not scored"
    if expected == SUSPICIOUS:                    # flagged OR in the suspicious zone both count
        return "met" if verdict in (PHISHING, SUSPICIOUS) else "missed"
    return "met" if expected == verdict else "missed"


if __name__ == "__main__":
    # parse check: prints every (section, expected, url) entry
    for number, (name, expectation, url) in enumerate(load_manual_tests(), start=1):
        print(f"{number:>2}. [{expectation:>19}] {url}   <- {name}")
