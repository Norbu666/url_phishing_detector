"""Two transparent rules that are checked BEFORE the model.

Reason: a model can only score patterns that exist in its training data. The
50,000-row sample contains no legitimate URL from github.com, wikipedia.org or
stackoverflow.com, and every google.com URL in it is a phishing page hosted on a
Google subdomain (docs.google.com, sites.google.com). Training on that file
cannot establish that https://github.com is safe. A small list of well-known
domains supplies that missing knowledge:

  Rule 1 - allow-list:  the host IS a trusted domain (bare or with "www.")
                        -> Legitimate. Subdomains are deliberately NOT trusted,
                        because anybody can publish under sites.google.com or
                        something.blogspot.com.
  Rule 2 - look-alike:  the host STARTS with a trusted domain but is a
                        different site (github.com.evil.example,
                        amazon.in.attacker.example) -> Phishing.

Each rule returns a verdict, or None when it does not apply - then the model decides.
"""
from pathlib import Path

from url_features import host_of

DEFAULT_ALLOWLIST = Path(__file__).parent / "allowlist.txt"

LEGITIMATE = "Legitimate"
PHISHING = "Phishing"
ALLOW_LIST = "allow-list"
LOOK_ALIKE = "look-alike rule"


def load_allowlist(path=DEFAULT_ALLOWLIST):
    """Read the trusted domains: one per line, '#' starts a comment, blank lines are ignored."""
    entries = set()
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        entry = raw_line.split("#", 1)[0].strip().lower().rstrip(".")
        if entry.startswith("www."):                 # "www.x.com" and "x.com" are the same trust
            entry = entry[4:]
        if entry:
            entries.add(entry)
    return frozenset(entries)


def is_allowlisted(host, allowlist):
    """True when the host is a listed domain itself or its 'www.' form - nothing deeper."""
    return host in allowlist or (host.startswith("www.") and host[4:] in allowlist)


def embeds_allowlisted_domain(host, allowlist):
    """True when the host starts with a listed domain but then keeps going.

    "github.com.evil.example" starts with the trusted "github.com" and has two or
    more labels left over (a different site). "google.com.br" keeps only one extra
    label, which is a normal country variant, so it is NOT treated as a look-alike.
    """
    labels = [part for part in host.split(".") if part]
    if labels[:1] == ["www"]:
        labels = labels[1:]
    # k = number of leading labels that would form the trusted name
    for k in range(1, len(labels) - 2 + 1):
        if ".".join(labels[:k]) in allowlist:
            return True
    return False


def rule_verdict(url, allowlist):
    """Apply the two rules to one URL. Returns (verdict, rule_name) or (None, None)."""
    host = host_of(url)
    if not host:
        return None, None
    if is_allowlisted(host, allowlist):
        return LEGITIMATE, ALLOW_LIST
    if embeds_allowlisted_domain(host, allowlist):
        return PHISHING, LOOK_ALIKE
    return None, None


if __name__ == "__main__":
    allow = load_allowlist()
    for example in ["https://github.com/anthropics", "https://www.amazon.in:443/products",
                    "https://sites.google.com/view/nextprojectpage2022", "https://github.com.evil.example",
                    "https://amazon.in.attacker.example/login", "https://google.com.br"]:
        print(f"{example:48s} -> {rule_verdict(example, allow)}")
