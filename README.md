# Phishing URL Detection System

A URL-only phishing detector: a linear SGD model over character n-grams and 34
structural URL features, plus two transparent rules that run before the model.
Every URL gets one of three verdicts - **Phishing**, **Suspicious** or
**Legitimate** - with the phishing probability and, on request, the inputs that
moved the score. Trained and evaluated on a 50,000-row sample of the PhiUSIIL
dataset (`data/phiusiil_sample_50k.csv`; the dataset's label is inverted so
that 1 = phishing).

## Quick start

```bash
pip install -r requirements.txt -r requirements-dev.txt
streamlit run app.py
```

The first run trains the model (about a minute) and saves it to
`models/url_sgd_model.joblib`; later runs load that file. A saved model is
reused only when the scikit-learn version, the dataset file and the model code
all match (checked via fingerprints), otherwise retraining happens
automatically.

## What the app offers

- **Check a URL** - verdict banner, probability, decision zones, a "why this
  verdict" chart of the largest feature contributions, and the 34 extracted
  structural features.
- **Bulk check** - paste or upload up to 5,000 URLs (one per line, `.txt` /
  `.csv`), see the table with a per-URL "decided by" column, download results
  as CSV.
- **Model Results** - held-out metrics (whole system and model alone),
  confusion matrix, threshold trade-off chart, rule statistics, the
  `trusted_domains.txt` manual test set, feature importance, and a random
  held-out URL to compare verdict against the known dataset label.

## Command-line tools

```bash
python train.py                # train, evaluate, save; print metrics + manual test set
python train.py --force        # retrain even if a saved model is still valid
python check_url.py https://github.com http://192.0.2.10/login
cat links.txt | python check_url.py --fail-on-phishing   # exit code 1 when flagged
python url_rules.py            # demo of the two rules on example URLs
python manual_test_set.py      # parse check for trusted_domains.txt
python url_model.py            # prints the held-out evaluation of the model alone
```

## How a verdict is made

1. **Allow-list rule** - the host is a trusted domain from `allowlist.txt`
   (bare or `www.` form) -> Legitimate. Subdomains are deliberately not
   trusted, because anyone can publish under `sites.google.com` or
   `something.blogspot.com`; a specific subdomain can be listed in full
   (`accounts.google.com`).
2. **Look-alike rule** - the host starts with a trusted domain but continues
   (`github.com.evil.example`) -> Phishing. One extra label is allowed
   (`google.com.br`), since that is a normal country variant.
3. **Model** - character TF-IDF (3-5 grams) joined with 34 structural features
   (lengths, digit/symbol ratios, host structure, suspicious words, ...),
   scaled, classified by `SGDClassifier(loss="log_loss")`. Probability >= 0.5
   -> Phishing; between the caution threshold and 0.5 -> Suspicious; below ->
   Legitimate. The caution threshold (0.20 for this dataset) is chosen on
   validation domains by the best F2 score, so the test set never influences it.

The dataset's legitimate URLs are mostly plain home pages. Without ordinary
paths in training, the model treats any normal path (`/questions`, `/en-us/`,
`/wiki/Page`) as a phishing sign and flags everyday URLs of well-known sites.
Each legitimate training URL is therefore expanded with 3 realistic benign
path variants (fixed seed, no network access - see
`augment_legitimate_training_urls` in `url_model.py`).

## Measured results

Held-out test set: 9,835 URLs from 9,589 domains never used for training
(phishing = positive class).

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Model alone | 0.9956 | 0.9988 | 0.9907 | 0.9947 |
| Whole system (rules + model) | 0.9956 | 0.9988 | 0.9907 | 0.9947 |

On this test set the rules decided 1 URL and never overrode the model; their
value shows on real-world URLs (e.g. `https://github.com/anthropics`, which
the model scores 0.55 because the sample contains no legitimate GitHub URL).

Manual test set (`trusted_domains.txt`, 28 scored expectations): **27 of 28
met**, up from 17 of 28 with the original model. The one remaining miss is
deliberate policy: `subdomain.google.com` is not allow-listed because
subdomains of trusted domains are never trusted by default. Phishing URLs are
never missed on this set (0 of 14, was 3 of 14).

| | Original model | Improved system |
| --- | --- | --- |
| Held-out F1 | 0.9951 | 0.9947 |
| Manual test set (28 scored) | 17 met | 27 met |
| Missed phishing (manual set) | 3 of 14 | 0 of 14 |

The small in-distribution F1 change (0.9951 -> 0.9947: 5 false alarms instead
of 1, 38 missed instead of 39) is the cost of correct behaviour on URLs that
do not look like the dataset's home-page-only legitimate rows.

## Testing

```bash
python -m pytest          # 33 tests: features, rules, manual parser, model, persistence, app
```

Continuous integration runs the same suite on every push
(`.github/workflows/ci.yml`).

## Limitations

- URL text and structure only - the page content, redirects and network
  behaviour are not inspected, so a URL check cannot guarantee that a site is
  safe.
- The model reflects its 50,000-row sample; brand-new phishing patterns that
  look like ordinary URLs can pass. The rules cover only the domains listed in
  `allowlist.txt`, which should stay small and verified.
- `models/url_sgd_model.joblib` is a pickle; only load files produced by this
  project's own `save_model`.
- Open redirects (`https://www.google.com/url?q=https://evil.example`) keep
  the trusted host in front, so the allow-list alone does not make them safe.
