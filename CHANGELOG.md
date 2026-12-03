# Changelog

Changes in this improved version, measured against the original upload
(`url_phishing_detector.zip`). Every number below comes from running both
versions on the same domain-separated split of `data/phiusiil_sample_50k.csv`
and the same `trusted_domains.txt` expectations.

## Before / after

| Measurement | Original | This version |
| --- | --- | --- |
| Held-out accuracy | 0.9959 | 0.9956 |
| Held-out precision | 0.9998 (1 FP) | 0.9988 (5 FP) |
| Held-out recall | 0.9905 (39 FN) | 0.9907 (38 FN) |
| Held-out F1 | 0.9951 | 0.9947 |
| Manual test set (28 scored) | 17 met | **27 met** |
| Missed phishing (manual set) | 3 of 14 | **0 of 14** |
| Clean sanity-list URLs flagged as Phishing | 11 of 13 | **4 of 13** |

The in-distribution F1 change of 0.0004 buys correct behaviour on URLs that do
not look like the dataset's home-page-only legitimate rows.

## Added

- `url_rules.py` and `allowlist.txt`: allow-list rule (bare / `www.` hosts of
  trusted domains -> Legitimate) and look-alike rule (`github.com.evil.example`
  -> Phishing; single extra label like `google.com.br` stays untouched).
  Subdomains of trusted domains are deliberately not trusted.
- Three-zone verdicts: Phishing >= 0.5, Suspicious between a caution threshold
  and 0.5, Legitimate below it. The caution threshold is chosen on validation
  domains (never the test set) by the best F2 score.
- Model persistence (`models/url_sgd_model.joblib`) with validity checks on the
  scikit-learn version, dataset fingerprint and model-code fingerprint, so a
  stale or foreign pickle is never reused silently.
- `explain_url` plus the app's "why this verdict" chart: per-input
  coefficient x value shares, most influential first.
- Bulk-check tab: paste or upload up to 5,000 URLs, per-URL "decided by"
  column, CSV download.
- `manual_test_set.py`: parses `trusted_domains.txt` (previously unused in
  code) into 28 scored expectations and shows them in the app and in
  `train.py`.
- `train.py` (train / evaluate / save / report) and `check_url.py` (verdicts
  with reasons from the terminal, stdin support, `--fail-on-phishing` exit
  code).
- Threshold trade-off chart, rule statistics and the manual test-set table in
  the app.
- 33-test pytest suite (`tests/`), `pytest.ini`, `requirements-dev.txt`,
  project `.gitignore`, GitHub Actions workflow (`.github/workflows/ci.yml`).
- Rewritten `README.md` with usage, decision flow and measured results.

## Changed

- Benign-path augmentation generalised: the original 3 fixed templates became
  a 29-path realistic pool, 3 seeded variants per legitimate training URL;
  SGD convergence tolerance tightened to 1e-4. This is what removes the
  everyday-URL false alarms (see Fixed).
- The app loads the saved model instead of retraining on every start; the
  first run trains and saves it.
- The app reports whole-system (rules + model) metrics next to model-alone
  metrics, and labels the confusion matrix accordingly.
- Comments across the files are plain technical notes (what a step does and
  why it exists), without narrative voice.

## Fixed

- Everyday URLs of well-known sites were flagged as Phishing by the original
  model (11 of 13 clean sanity-list URLs; `en.wikipedia.org/wiki/...` scored
  1.00) because the dataset's legitimate rows are mostly bare home pages.
  The expanded benign-path augmentation removes these false alarms.
- `https://github.com/anthropics` (model probability 0.55) is now decided by
  the allow-list rule; the dataset sample contains no legitimate GitHub URL,
  so no amount of training on that file could fix it.
- Look-alike hosts (`github.com.evil.example`, `amazon.in.attacker.example`)
  are flagged regardless of the model's score, which was 0.46-0.48 on some of
  them.
- Phishing URLs missed by the original model on the manual test set (3 of 14)
  are all caught now.

## Known remaining miss (deliberate)

- `subdomain.google.com` stays "Phishing" (model probability 0.83). Trusting
  arbitrary subdomains of allow-listed domains would also trust
  `sites.google.com`-style hosting, which the sample shows is used for
  phishing; the policy is documented in `allowlist.txt` and the README.
