"""
URL-only phishing model: construction, training, evaluation, persistence, explanation.

Executing this file directly prints the evaluation results:
    python url_model.py
"""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import random                                               # fixed-seed sampling of benign path variants
from urllib.parse import urlparse, urlunparse   # urlparse: split a URL; urlunparse: build one back

import joblib                                              # saving / loading the trained model
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer   # turns text into weighted character patterns
from sklearn.pipeline import FeatureUnion                     # runs several feature builders side by side
from sklearn.linear_model import SGDClassifier                # the one model used in this project
from sklearn.metrics import (accuracy_score, fbeta_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit         # splits data so a group stays in ONE side only
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler              # puts numeric features on the same scale

from url_features import FEATURES, URLNumericFeatures, extract_features, normalize_url   # URL -> numbers step
from url_rules import ALLOW_LIST, LOOK_ALIKE, load_allowlist, rule_verdict   # checked before the model

# Location of the dataset sample
DATA = Path(__file__).parent / "data" / "phiusiil_sample_50k.csv"

# Location of the saved model file (created by train.py or the app); lets the app
# and the command-line tools reuse a trained model instead of retraining per start
MODEL_DIR = Path(__file__).parent / "models"
MODEL_FILE = MODEL_DIR / "url_sgd_model.joblib"

# Decision boundaries - three verdicts per URL:
#   probability >= PHISHING_THRESHOLD                      -> "Phishing"
#   caution_threshold <= probability < PHISHING_THRESHOLD  -> "Suspicious" (not flagged, but worth a second look)
#   probability < caution_threshold                        -> "Legitimate"
# The caution threshold is chosen on validation domains during training and stored
# with the model; DEFAULT_CAUTION_THRESHOLD is the fallback when no trained model exists.
PHISHING_THRESHOLD = 0.5
DEFAULT_CAUTION_THRESHOLD = 0.2
CAUTION_GRID = [round(t, 2) for t in np.arange(0.05, PHISHING_THRESHOLD, 0.05)]   # 0.05, 0.10, ... 0.45

# Names of the three verdicts
PHISHING, SUSPICIOUS, LEGITIMATE = "Phishing", "Suspicious", "Legitimate"


def build_model():
    """Character n-grams learn URL patterns; numeric features add structure."""
    # Two feature builders whose outputs are joined together
    features = FeatureUnion([
        # 1) Character TF-IDF: every 3-5 character piece of the URL (e.g. "log",
        #    "ogin", ".xyz") becomes a feature, weighted by how informative it is
        ("characters", TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=2,   # pieces of 3 to 5 characters, seen in >= 2 URLs
            max_features=50_000, sublinear_tf=True,          # keep the 50,000 most useful pieces
        )),
        # 2) Numeric structure features (length, dots, hyphens, ...), then scaled
        ("structure", Pipeline([
            ("extract", URLNumericFeatures()),
            ("scale", StandardScaler(with_mean=False)),      # with_mean=False keeps the sparse data format
        ])),
    ])
    return Pipeline([
        ("features", features),
        # The classifier: SGD with logistic loss (gives phishing probabilities)
        ("classifier", SGDClassifier(
            loss="log_loss", max_iter=100,
            tol=1e-4,                  # train until the loss improves by < 0.0001 (more passes than the default 0.001)
            class_weight="balanced",     # give both classes equal importance
            alpha=1e-5,                  # regularization strength (prevents overfitting)
            random_state=42,
        )),
    ])


def load_url_data(path=DATA):
    """Read the CSV and return URLs, labels and domains."""
    df = pd.read_csv(path)
    # Drop rows with a missing URL, label or domain
    df = df.dropna(subset=["URL", "label", "Domain"]).copy()
    # Label mapping: the UCI file uses 1 = legitimate, 0 = phishing; inverted here so 1 = phishing
    y = (1 - df["label"].astype(int)).astype(int)
    urls = df["URL"].astype(str)
    groups = df["Domain"].astype(str).str.lower()   # domain name, used to group rows for the split
    return urls, y, groups


def split_by_domain(urls, y, groups, test_size=0.2, random_state=42):
    """Keep a domain entirely in train OR test to reduce memorization leakage."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    # groups= makes sure no domain appears on both sides of the split
    train_idx, test_idx = next(splitter.split(urls, y, groups))
    return train_idx, test_idx


def split_validation_by_domain(train_idx, y, groups, test_size=0.15, random_state=7):
    """Hold out part of the training domains to choose where the "suspicious" zone starts.

    Only training domains take part, so the test set is never used for this choice.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    fit_idx, val_idx = next(splitter.split(train_idx, y.iloc[train_idx], groups.iloc[train_idx]))
    return train_idx[fit_idx], train_idx[val_idx]   # positions are relative to train_idx


# Realistic benign paths used to expand legitimate training URLs with ordinary
# structure. The dataset's legitimate URLs are mostly plain home pages, so without
# ordinary paths in training the model treats any normal path ("/questions",
# "/en-us/", "/wiki/Page") as a phishing sign.
BENIGN_PATHS = [
    ("/about", ""), ("/contact", ""), ("/blog", ""), ("/help", ""), ("/faq", ""),
    ("/terms", ""), ("/privacy", ""), ("/careers", ""), ("/products", ""), ("/services", ""),
    ("/en-us/", ""), ("/en/", ""), ("/news", ""), ("/category/electronics", ""), ("/tag/python", ""),
    ("/wiki/Python_(programming_language)", ""), ("/questions/12345/how-to-sort-a-list", ""),
    ("/docs/3/", ""), ("/docs/api/stable/", ""), ("/item-12345", ""), ("/p/9876543210", ""),
    ("/search", "q=example+query"), ("/watch", "v=abc123"), ("/user/profile", ""),
    ("/login", ""), ("/signin", ""), ("/account", ""), ("/cart", ""), ("/checkout", ""),
]
BENIGN_VARIANTS_PER_URL = 3


def augment_legitimate_training_urls(urls, labels):
    """Add benign URL-shape variants to legitimate training rows.

    Each legitimate URL is repeated with BENIGN_VARIANTS_PER_URL extra paths
    (same scheme and host, new path/query) sampled from BENIGN_PATHS. The fixed
    seed keeps the sampled variants identical across runs.
    """
    augmented_urls = list(urls)               # start with the real URLs
    augmented_labels = list(labels)
    sampler = random.Random(42)               # fixed seed -> the same variants on every run
    for url, label in zip(urls, labels):
        if int(label) != 0:                   # only legitimate (0) rows are expanded
            continue
        parsed = urlparse(str(url))
        if not parsed.netloc:                 # skip URLs without a host
            continue
        for path, query in sampler.sample(BENIGN_PATHS, BENIGN_VARIANTS_PER_URL):
            # Rebuild the URL: same scheme and host, new path/query
            variant = urlunparse((parsed.scheme or "https", parsed.netloc,
                                  path, "", query, ""))
            augmented_urls.append(variant)
            augmented_labels.append(0)        # variants are labelled legitimate
    return pd.Series(augmented_urls), pd.Series(augmented_labels, dtype=int)


def _fit_and_evaluate(urls, y, train_idx, test_idx):
    """Train on the training rows and predict the untouched test rows."""
    model = build_model()
    # Augmentation applies to training rows only; the test set stays real and untouched
    train_urls, train_labels = augment_legitimate_training_urls(
        urls.iloc[train_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
    )
    model.fit(train_urls, train_labels)        # fit on the augmented training rows
    pred = model.predict(urls.iloc[test_idx])  # predictions for the untouched test URLs
    metrics = {
        "accuracy": accuracy_score(y.iloc[test_idx], pred),
        "precision": precision_score(y.iloc[test_idx], pred, zero_division=0),
        "recall": recall_score(y.iloc[test_idx], pred, zero_division=0),
        "f1": f1_score(y.iloc[test_idx], pred, zero_division=0),
        "train_rows": len(train_idx), "test_rows": len(test_idx),
        "training_rows_after_augmentation": len(train_urls),
    }
    return model, metrics, (urls.iloc[test_idx], y.iloc[test_idx], pred)


def evaluate_url_model(path=DATA):
    """Train on the training domains and measure performance on unseen domains. """
    urls, y, groups = load_url_data(path)
    train_idx, test_idx = split_by_domain(urls, y, groups)   # split BEFORE augmenting
    model, metrics, test_data = _fit_and_evaluate(urls, y, train_idx, test_idx)
    metrics["test_domains"] = int(groups.iloc[test_idx].nunique())
    return model, metrics, test_data


def choose_caution_threshold(model, urls, labels):
    """Pick the probability where the "suspicious" zone starts.

    Each candidate threshold is scored on validation URLs from unseen domains; the
    one with the best F2 score is kept. F2 weighs recall twice as much as
    precision: a missed phishing URL costs more than a false alarm.
    """
    probabilities = model.predict_proba(urls)[:, 1]
    labels = np.asarray(labels)
    scores = [fbeta_score(labels, probabilities >= t, beta=2, zero_division=0) for t in CAUTION_GRID]
    return float(CAUTION_GRID[int(np.argmax(scores))])


def data_signature(path=DATA):
    """Short fingerprint of the dataset file (a saved model is only reused with the same data)."""
    digest = sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def code_signature():
    """Short fingerprint of the code that defines the model (url_features.py + url_model.py).

    A change to either file invalidates any saved model, forcing a retrain instead
    of silently reusing the old behaviour.
    """
    digest = sha256()
    for name in ("url_features.py", "url_model.py"):
        digest.update((Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()[:16]


def train_url_model(path=DATA):
    """Train, evaluate and pack everything the app and the CLIs need into one dict."""
    urls, y, groups = load_url_data(path)
    train_idx, test_idx = split_by_domain(urls, y, groups)          # the same split as always
    fit_idx, val_idx = split_validation_by_domain(train_idx, y, groups)

    # 1) A temporary model is fit on 85% of the training domains; its scores on the
    #    remaining 15% decide where the "suspicious" zone starts. It is discarded afterwards.
    temp_model = build_model()
    temp_model.fit(*augment_legitimate_training_urls(
        urls.iloc[fit_idx].reset_index(drop=True), y.iloc[fit_idx].reset_index(drop=True)))
    caution_threshold = choose_caution_threshold(temp_model, urls.iloc[val_idx], y.iloc[val_idx])
    val_probabilities = temp_model.predict_proba(urls.iloc[val_idx])[:, 1]
    val_labels = y.iloc[val_idx].to_numpy()
    val_flagged = val_probabilities >= caution_threshold
    caution_metrics = {
        "threshold": caution_threshold,
        "precision": precision_score(val_labels, val_flagged, zero_division=0),
        "recall": recall_score(val_labels, val_flagged, zero_division=0),
    }

    # 2) The final model: fit on every training domain, evaluated on the same unseen test URLs
    model, metrics, (test_urls, y_test, predictions) = _fit_and_evaluate(urls, y, train_idx, test_idx)
    metrics["test_domains"] = int(groups.iloc[test_idx].nunique())
    probabilities = model.predict_proba(test_urls)[:, 1]

    # 3) The two rules (allow-list, look-alike) are part of the deployed system, so the
    #    test URLs are also scored with the rules applied on top of the model's predictions.
    allowlist = load_allowlist()
    with_rules = predictions.copy()
    rule_stats = {ALLOW_LIST: {"legitimate": 0, "phishing": 0}, LOOK_ALIKE: {"legitimate": 0, "phishing": 0}}
    rule_changes = {"changed": 0, "fixed": 0, "broke": 0}   # how the rules altered the model's predictions
    for position, (url, label) in enumerate(zip(test_urls, y_test)):
        verdict, rule = rule_verdict(url, allowlist)
        if rule is None:
            continue
        rule_stats[rule]["phishing" if label == 1 else "legitimate"] += 1
        new_prediction = 1 if verdict == PHISHING else 0
        if new_prediction != predictions[position]:
            rule_changes["changed"] += 1
            rule_changes["fixed" if new_prediction == label else "broke"] += 1
        with_rules[position] = new_prediction
    metrics_with_rules = {
        "accuracy": accuracy_score(y_test, with_rules),
        "precision": precision_score(y_test, with_rules, zero_division=0),
        "recall": recall_score(y_test, with_rules, zero_division=0),
        "f1": f1_score(y_test, with_rules, zero_division=0),
    }

    bundle = {
        "model": model,
        "metrics": metrics,                      # the model on its own
        "metrics_with_rules": metrics_with_rules,  # the whole system: rules + model
        "rule_stats": rule_stats,                # how many test URLs each rule decided, by true label
        "rule_changes": rule_changes,            # test predictions the rules overrode
        "predictions_with_rules": with_rules,    # held-out predictions of the whole system (rules + model)
        "test_urls": test_urls.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "predictions": predictions,
        "probabilities": probabilities,           # held-out phishing probabilities (for the threshold chart)
        "phishing_threshold": PHISHING_THRESHOLD,
        "caution_threshold": caution_threshold,
        "caution_metrics": caution_metrics,       # measured on the validation domains
        "info": {
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "scikit_learn_version": sklearn.__version__,
            "data_file": Path(path).name,
            "data_signature": data_signature(path),
            "code_signature": code_signature(),
            "fit_rows": int(len(fit_idx)),
            "validation_rows": int(len(val_idx)),
        },
    }
    return bundle


def save_model(bundle, path=MODEL_FILE):
    """Write the model and its results to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)   # create models/ if it does not exist
    joblib.dump(bundle, path)
    return path


def load_model(path=MODEL_FILE, data_path=DATA):
    """Return the saved model bundle, or None when there is no usable one.

    A saved bundle is reused only when the scikit-learn version, the dataset file
    and the model code all match; otherwise it is ignored and the caller retrains.
    The file is a pickle, so it must only come from this project's own save_model().
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
        info = bundle["info"]
    except Exception:                               # missing keys or a damaged file
        return None
    if info.get("scikit_learn_version") != sklearn.__version__:
        return None
    if info.get("data_signature") != data_signature(data_path):
        return None
    if info.get("code_signature") != code_signature():
        return None
    return bundle


def load_or_train(path=DATA, model_path=MODEL_FILE, force=False, log=print):
    """Return the saved model when it is still valid; otherwise train, save and return a new one."""
    if not force:
        bundle = load_model(model_path, path)
        if bundle is not None:
            if log:
                log(f"Loaded saved model from {model_path} (trained {bundle['info']['trained_at']}).")
            return bundle
        if log:
            log("No up-to-date saved model found - training a new one...")
    bundle = train_url_model(path)
    saved_to = save_model(bundle, model_path)
    if log:
        log(f"Model trained and saved to {saved_to}.")
    return bundle


def verdicts(probabilities, caution_threshold=DEFAULT_CAUTION_THRESHOLD):
    """Turn phishing probabilities into verdict labels (Phishing / Suspicious / Legitimate)."""
    labels = []
    for probability in probabilities:
        if probability >= PHISHING_THRESHOLD:
            labels.append(PHISHING)
        elif probability >= caution_threshold:
            labels.append(SUSPICIOUS)
        else:
            labels.append(LEGITIMATE)
    return labels


def predict_urls(model, urls, caution_threshold=DEFAULT_CAUTION_THRESHOLD, allowlist=()):
    """Score many URLs at once. Returns a table: url, probability, verdict, decided by.

    Every URL gets the model's probability; the verdict is the model's three-zone
    label, overridden by the allow-list or look-alike rule when one applies. The
    last column records which of the three made the call.
    """
    urls = [str(url) for url in urls]
    if not urls:
        raise ValueError("predict_urls needs at least one URL")
    cleaned = [normalize_url(url) for url in urls]
    probabilities = model.predict_proba(cleaned)[:, 1]
    table = pd.DataFrame({
        "url": urls,
        "probability": [float(p) for p in probabilities],
        "verdict": verdicts(probabilities, caution_threshold),
        "decided by": "model",
    })
    for position, clean_url in enumerate(cleaned):
        verdict, rule = rule_verdict(clean_url, allowlist)
        if verdict is not None:
            table.loc[position, ["verdict", "decided by"]] = [verdict, rule]
    return table


def feature_names(model):
    """Names of all model inputs in column order.

    FeatureUnion combines character TF-IDF columns first, then the 34 structural
    columns; this list follows that same order so it lines up with classifier.coef_.
    """
    char_vectorizer = dict(model.named_steps["features"].transformer_list)["characters"]
    return char_vectorizer.get_feature_names_out().tolist() + list(FEATURES)


def explain_url(model, url, top_n=6):
    """Show which inputs pushed this URL's score the most, in each direction.

    The model is linear, so its score is simply: intercept + sum of
    (coefficient x value) over every input. Each product is one feature's share.
    Returns (toward_phishing, toward_legitimate, intercept): the inputs with the
    largest positive and negative shares, most extreme first.
    """
    clean_url = normalize_url(url)
    features = model.named_steps["features"]
    classifier = model.named_steps["classifier"]

    values = features.transform([clean_url])          # sparse table: 1 row for this URL
    coefficients = classifier.coef_[0]
    shares = np.asarray(values.multiply(coefficients).todense()).ravel()   # signed: > 0 pushes toward phishing
    names = feature_names(model)
    n_character_features = len(names) - len(FEATURES)
    raw = extract_features(clean_url)                 # unscaled structural values, for display

    rows = []
    for column in np.flatnonzero(shares):
        if column < n_character_features:
            piece = names[column]
            what = f'character piece "{piece}"' + (f" x{clean_url.count(piece)}" if clean_url.count(piece) > 1 else "")
        else:
            value = raw[names[column]]
            shown = value if float(value).is_integer() else f"{value:.3f}"   # 7 stays 7, 0.17241... becomes 0.172
            what = f"{names[column]} = {shown}"
        rows.append({"what": what, "share": float(shares[column]),
                     "direction": "Pushes toward phishing" if shares[column] > 0 else "Pushes toward legitimate"})
    table = pd.DataFrame(rows, columns=["what", "share", "direction"])
    table = table.sort_values("share", ascending=False).reset_index(drop=True)
    toward_phishing = table[table["share"] > 0].head(top_n)
    toward_legitimate = table[table["share"] < 0].tail(top_n).iloc[::-1]   # most negative first
    return toward_phishing, toward_legitimate, float(classifier.intercept_[0])


if __name__ == "__main__":
    _, metrics, _ = evaluate_url_model()
    print("URL-only model (domain-separated test set; phishing = positive class)")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
