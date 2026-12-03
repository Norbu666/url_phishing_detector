
import ipaddress                    # checks whether a host is an IP address
import re                           # regular expressions (pattern matching in text)
from urllib.parse import unquote, urlparse   # unquote: decode %20-style text; urlparse: split a URL into parts

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin   # make this class a scikit-learn pipeline step

# Names of all numeric features, in a fixed order. The model must always see
# the columns in this exact order.
FEATURES = [
    "url_length", "host_length", "path_length", "query_length", "fragment_length",
    "is_ip", "is_https", "has_port", "has_username", "has_at", "has_punycode",
    "n_subdomains", "n_host_labels", "n_dots", "n_hyphens", "n_underscores",
    "n_digits", "digit_ratio", "n_letters", "letter_ratio", "n_percent_encoded",
    "n_query_params", "n_equals", "n_ampersands", "n_slashes", "n_backslashes",
    "n_special", "special_ratio", "has_double_slash_path", "has_suspicious_word",
    "has_url_shortener", "has_ip_like_text", "host_digit_ratio", "path_digit_ratio",
]

# Words often used in phishing URLs to look official
SUSPICIOUS_WORDS = (
    "login", "signin", "verify", "verification", "account", "secure", "update",
    "password", "wallet", "banking", "confirm", "authentication", "payment",
    "recover", "support", "webscr", "ebayisapi", "credential",
)

# Link-shortening services; they hide the real destination
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly"}


def normalize_url(url):
    """Clean a typed URL so it can be parsed.

    Strips spaces and adds https:// when the scheme is missing
    (e.g. 'example.com/login' becomes 'https://example.com/login').
    """
    value = str(url or "").strip()              # None / empty -> "", remove outer spaces
    if not value:
        return ""

    # If the text does not start with a scheme like http:// or ftp://, add https://
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "https://" + value.lstrip("/")
    return value


def _safe_parse(url):
    """Split a URL into parts without crashing on badly formed input.

    Returns (normalized text, parsed parts, lowercase host name, port number).
    """
    value = normalize_url(url)
    try:
        parsed = urlparse(value)                              # split into scheme, host, path, query...
        host = (parsed.hostname or "").lower().rstrip(".")    # host in lowercase, no trailing dot
        port = parsed.port  # accessing .port can raise ValueError
    except ValueError:
        # Malformed URL (e.g. invalid port): fall back to a harmless placeholder
        parsed, host, port = urlparse("https://invalid.invalid"), "", None
    return value, parsed, host, port


def host_of(url):
    """Lowercase host name of a URL, or '' when it cannot be parsed."""
    return _safe_parse(url)[2]


def extract_features(url):
    """Turn one URL into a dictionary of numeric features."""
    value, parsed, host, port = _safe_parse(url)

    # Host split into parts, e.g. "mail.google.com" -> ["mail", "google", "com"]
    labels = [part for part in host.split(".") if part]

    # Is the host a raw IP address (e.g. 192.168.1.5)? Attackers often use them.
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0

    # The different parts of the URL
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""

    # Counts used by the features below
    n = max(len(value), 1)                                  # URL length (at least 1 to avoid dividing by 0)
    letters = sum(ch.isalpha() for ch in value)             # number of letters
    digits = sum(ch.isdigit() for ch in value)              # number of digits
    special = sum(not ch.isalnum() for ch in value)         # number of symbols (anything not a letter/digit)
    host_digits = sum(ch.isdigit() for ch in host)          # digits inside the host name
    path_digits = sum(ch.isdigit() for ch in path)          # digits inside the path
    decoded = unquote(value).lower()                        # decode %xx text and lowercase it
    host_is_shortener = host in SHORTENERS                  # known link shortener?
    suspicious = any(word in decoded for word in SUSPICIOUS_WORDS)   # contains a suspicious word?
    query_params = len([p for p in query.split("&") if p]) if query else 0   # number of ?a=1&b=2 parameters

    return {
        # --- lengths
        "url_length": len(value), "host_length": len(host),
        "path_length": len(path), "query_length": len(query),
        "fragment_length": len(fragment),
        # --- yes/no flags (1 = yes, 0 = no)
        "is_ip": is_ip,
        "is_https": int(parsed.scheme.lower() == "https"),
        "has_port": int(port is not None),
        "has_username": int(bool(parsed.username)),
        "has_at": int("@" in value),                         # '@' can hide the real host
        "has_punycode": int("xn--" in host),                 # look-alike (non-English) characters
        # --- host structure
        "n_subdomains": max(len(labels) - 2, 0),             # parts before the main domain
        "n_host_labels": len(labels),
        # --- character counts
        "n_dots": value.count("."), "n_hyphens": value.count("-"),
        "n_underscores": value.count("_"), "n_digits": digits,
        "digit_ratio": digits / n, "n_letters": letters,
        "letter_ratio": letters / n,
        "n_percent_encoded": len(re.findall(r"%[0-9a-fA-F]{2}", value)),  # %20-style encoded characters
        "n_query_params": query_params, "n_equals": value.count("="),
        "n_ampersands": value.count("&"), "n_slashes": value.count("/"),
        "n_backslashes": value.count("\\"), "n_special": special,
        "special_ratio": special / n,
        # --- suspicious patterns
        "has_double_slash_path": int("//" in path),
        "has_suspicious_word": int(suspicious),
        "has_url_shortener": int(host_is_shortener),
        "has_ip_like_text": int(bool(re.search(r"(?:\d{1,3}\.){3}\d{1,3}", value))),  # 1.2.3.4-like text anywhere
        # --- digit shares inside the host and path
        "host_digit_ratio": host_digits / max(len(host), 1),
        "path_digit_ratio": path_digits / max(len(path), 1),
    }


def features_dataframe(urls):
    """Turn many URLs into a table (one row per URL, columns in FEATURES order)."""
    return pd.DataFrame([extract_features(u) for u in urls], columns=FEATURES)


class URLNumericFeatures(BaseEstimator, TransformerMixin):
    """scikit-learn transformer that converts URL strings to numeric features.

    Lets the feature extraction be used as a step inside a scikit-learn
    Pipeline.
    """
    def fit(self, X, y=None):
        # Nothing to learn: the features are computed by fixed rules
        return self

    def transform(self, X):
        # Accept a pandas Series / numpy array / list of URL strings
        if hasattr(X, "ravel"):
            urls = X.to_numpy() if hasattr(X, "to_numpy") else list(X)
        else:
            urls = list(X)
        # Return a plain number table (rows = URLs, columns = FEATURES)
        return features_dataframe(urls).to_numpy(dtype=float)
