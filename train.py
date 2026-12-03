"""Train, evaluate and save the URL model from the command line.

Usage:
    python train.py            # reuse the saved model while it is still valid
    python train.py --force    # train again (after a change to the code or the data)

Training takes about a minute: a temporary model first picks the start of the
"suspicious" zone on validation domains, then the final model is trained on every
training domain and evaluated on the unseen test domains. The result is saved to
models/url_sgd_model.joblib and reused by the Streamlit app and check_url.py.
"""
import argparse

from manual_test_set import DEFAULT_PATH as MANUAL_TESTS
from manual_test_set import load_manual_tests, outcome
from url_model import load_or_train, predict_urls
from url_rules import load_allowlist


def manual_test_table(model, caution_threshold, allowlist):
    """Score the hand-written test URLs. Returns (table, met, scored)."""
    tests = load_manual_tests(MANUAL_TESTS)
    table = predict_urls(model, [url for _, _, url in tests], caution_threshold, allowlist)
    table.insert(1, "expected", [expected for _, expected, _ in tests])
    table["outcome"] = [outcome(expected, verdict)
                        for expected, verdict in zip(table["expected"], table["verdict"])]
    scored = table[table["outcome"] != "not scored"]
    return table, int((scored["outcome"] == "met").sum()), len(scored)


def main():
    parser = argparse.ArgumentParser(description="Train, evaluate and save the URL phishing model.")
    parser.add_argument("--force", action="store_true",
                        help="train again even when a saved model is still valid")
    args = parser.parse_args()

    bundle = load_or_train(force=args.force)
    model, caution = bundle["model"], bundle["caution_threshold"]
    metrics, with_rules = bundle["metrics"], bundle["metrics_with_rules"]

    print(f"\nHeld-out test set: {metrics['test_rows']:,} URLs from {metrics['test_domains']:,} domains "
          f"never used for training (phishing = positive class)")
    print(f"  model alone   : accuracy {metrics['accuracy']:.4f}  precision {metrics['precision']:.4f}  "
          f"recall {metrics['recall']:.4f}  F1 {metrics['f1']:.4f}")
    print(f"  rules + model : accuracy {with_rules['accuracy']:.4f}  precision {with_rules['precision']:.4f}  "
          f"recall {with_rules['recall']:.4f}  F1 {with_rules['f1']:.4f}")
    for rule, counts in bundle["rule_stats"].items():
        print(f"  {rule:16s}: decided {counts['legitimate'] + counts['phishing']:,} test URLs "
              f"({counts['legitimate']:,} legitimate, {counts['phishing']:,} phishing)")
    changes = bundle["rule_changes"]
    print(f"  the rules overrode the model on {changes['changed']} test URL(s) "
          f"({changes['fixed']} became correct, {changes['broke']} became wrong)")

    caution_metrics = bundle["caution_metrics"]
    print("\nDecision zones (model probability):")
    print(f"  Phishing   : {bundle['phishing_threshold']:.2f} and above")
    print(f"  Suspicious : {caution:.2f} up to {bundle['phishing_threshold']:.2f} - start chosen on "
          f"{bundle['info']['validation_rows']:,} validation URLs (precision {caution_metrics['precision']:.4f}, "
          f"recall {caution_metrics['recall']:.4f} there)")
    print(f"  Legitimate : below {caution:.2f}")

    print(f"\nTraining rows: {metrics['train_rows']:,} real URLs, "
          f"{metrics['training_rows_after_augmentation']:,} after benign-path augmentation")

    table, met, scored = manual_test_table(model, caution, load_allowlist())
    print(f"\nManual test set (trusted_domains.txt): {met} of {scored} scored expectations met")
    show = table[["url", "expected", "probability", "verdict", "decided by", "outcome"]].copy()
    show["probability"] = show["probability"].map("{:.3f}".format)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
