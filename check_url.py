"""Check URLs for phishing from the command line.

Usage:
    python check_url.py https://github.com http://192.0.2.10/login
    cat links.txt | python check_url.py          # one URL per line from stdin
    python check_url.py --top 5 https://example.com

Every URL is printed with its verdict, the model's phishing probability, which of
the three decision-makers (allow-list rule, look-alike rule, model) made the call,
and the inputs that pushed the model's score the most in each direction.
"""
import argparse
import sys

from url_model import explain_url, load_or_train, predict_urls
from url_features import normalize_url
from url_rules import ALLOW_LIST, LOOK_ALIKE, load_allowlist

RULE_NOTES = {
    ALLOW_LIST: "The host is a trusted domain in allowlist.txt, so the rule overrides the model.",
    LOOK_ALIKE: "The host starts with a trusted domain but is a different site, so the rule overrides the model.",
}


def main():
    parser = argparse.ArgumentParser(description="Check URLs for phishing.")
    parser.add_argument("urls", nargs="*", help="URLs to check; when empty, one URL per line is read from stdin")
    parser.add_argument("--top", type=int, default=3, help="reasons to show in each direction (default 3)")
    parser.add_argument("--force", action="store_true", help="retrain the model first")
    parser.add_argument("--fail-on-phishing", action="store_true",
                        help="exit with code 1 when at least one URL is Phishing or Suspicious")
    args = parser.parse_args()

    urls = args.urls
    if not urls:
        if sys.stdin.isatty():
            parser.error("no URLs given - pass them as arguments or pipe them on stdin")
        urls = [line.strip() for line in sys.stdin if line.strip()]
    if not urls:
        parser.error("no URLs found")

    bundle = load_or_train(force=args.force, log=lambda message: print(message, file=sys.stderr))
    results = predict_urls(bundle["model"], urls, bundle["caution_threshold"], load_allowlist())

    for row in results.to_dict("records"):
        print(f"\n{row['url']}")
        print(f"  Verdict: {row['verdict']}   (model probability {row['probability']:.1%})   "
              f"decided by: {row['decided by']}")
        if row["decided by"] in RULE_NOTES:
            print(f"  {RULE_NOTES[row['decided by']]}")
        toward_phishing, toward_legitimate, _ = explain_url(
            bundle["model"], normalize_url(row["url"]), top_n=args.top)
        if len(toward_phishing):
            print("  pushes toward phishing  : " + "; ".join(f"{r.what} ({r.share:+.2f})" for r in toward_phishing.itertuples()))
        if len(toward_legitimate):
            print("  pushes toward legitimate: " + "; ".join(f"{r.what} ({r.share:+.2f})" for r in toward_legitimate.itertuples()))

    counts = results["verdict"].value_counts()
    print(f"\n{len(results)} URL(s) checked: " + ", ".join(f"{counts.get(label, 0)} {label.lower()}"
                                                         for label in ("Phishing", "Suspicious", "Legitimate")))
    flagged = results["verdict"].isin(["Phishing", "Suspicious"]).any()
    return 1 if args.fail_on_phishing and flagged else 0


if __name__ == "__main__":
    sys.exit(main())
