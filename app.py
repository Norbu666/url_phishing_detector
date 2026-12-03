from pathlib import Path
import random

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from manual_test_set import DEFAULT_PATH as MANUAL_TESTS
from manual_test_set import load_manual_tests, outcome
from url_features import FEATURES, extract_features, normalize_url
from url_model import (DATA, PHISHING_THRESHOLD, LEGITIMATE, PHISHING, SUSPICIOUS,
                       explain_url, load_or_train, predict_urls)
from url_rules import ALLOW_LIST, LOOK_ALIKE, load_allowlist


# -------------------- CONFIGURATION --------------------

MAX_BULK_URLS = 5000

st.set_page_config(
    page_title="Phishing URL Detection System",
    page_icon="🔐",
    layout="wide",
)

st.title("🔐 Phishing URL Detection System")
st.write(
    "A machine-learning system that analyzes URL text and structure "
    "to estimate whether a URL may be phishing."
)

tab_check, tab_bulk, tab_results = st.tabs(["🔍 Check a URL", "📁 Bulk check", "📊 Model Results"])


# -------------------- ONE SHARED MODEL --------------------

@st.cache_resource(show_spinner="Loading the URL model (the first run trains it - about a minute)...")
def get_url_model():
    """Load the trained model bundle once and cache it across reruns.

    Both tabs use the same model. The bundle also carries the held-out test
    predictions and labels used for evaluation. The first run on a machine
    trains and saves the model (models/url_sgd_model.joblib); later runs load
    that file (retraining happens automatically when the data or code changed).
    """
    return load_or_train(DATA, log=None)


bundle = get_url_model()
model = bundle["model"]
caution_threshold = bundle["caution_threshold"]
allowlist = load_allowlist()   # re-read on every rerun so edits to allowlist.txt apply at once

VERDICT_DISPLAY = {
    PHISHING: ("error", "⚠️ Potential Phishing URL Detected"),
    SUSPICIOUS: ("warning", "🟡 Suspicious URL - below the phishing line, but worth a closer look"),
    LEGITIMATE: ("success", "✅ Likely Legitimate URL"),
}

RULE_CAPTIONS = {
    ALLOW_LIST: "The allow-list rule made this call: the host is a trusted domain in allowlist.txt (bare or www.).",
    LOOK_ALIKE: "The look-alike rule made this call: the host starts with a trusted domain but is a different site.",
}


def show_verdict(verdict, probability, decided_by):
    """Render the verdict banner, the probability metric and its progress bar."""
    kind, message = VERDICT_DISPLAY[verdict]
    {"error": st.error, "warning": st.warning, "success": st.success}[kind](message)
    st.metric("Phishing Probability", f"{probability * 100:.2f}%")
    st.progress(probability)
    if decided_by in RULE_CAPTIONS:
        st.caption(RULE_CAPTIONS[decided_by])


def read_bulk_urls(text, uploaded_file, limit=MAX_BULK_URLS):
    """Merge pasted lines and an uploaded file into a de-duplicated list of URLs."""
    lines = []
    if text and text.strip():
        lines.extend(text.splitlines())
    if uploaded_file is not None:
        lines.extend(uploaded_file.getvalue().decode("utf-8", errors="replace").splitlines())
    urls, seen = [], set()
    for line in lines:
        url = line.strip()
        if not url or url.lower() in ("url", "urls") or url.startswith("#") or url in seen:
            continue
        seen.add(url)
        urls.append(url)
    return urls[:limit]


# -------------------- TAB 1: CHECK A URL --------------------

with tab_check:
    st.subheader("Check Website URL")
    st.write("Enter a URL to get its verdict and the model's phishing probability.")

    url = st.text_input("Enter URL", placeholder="https://example.com")

    if st.button("Check URL", type="primary"):
        if not url.strip():
            st.warning("Please enter a URL.")
        else:
            try:
                result = predict_urls(model, [url], caution_threshold, allowlist).iloc[0]
                probability = float(result["probability"])
                st.divider()
                show_verdict(result["verdict"], probability, result["decided by"])
                st.caption(f"Decision zones: Phishing ≥ {PHISHING_THRESHOLD:.2f} · "
                           f"Suspicious {caution_threshold:.2f}–{PHISHING_THRESHOLD:.2f} · "
                           f"Legitimate < {caution_threshold:.2f}")

                clean_url = normalize_url(url)

                with st.expander("Why this verdict? The inputs that moved the score most"):
                    st.write(
                        "The model is linear: score = intercept + Σ (coefficient × value) over all "
                        "inputs. Positive shares push toward phishing, negative shares toward legitimate."
                    )
                    toward_phishing, toward_legitimate, intercept = explain_url(model, clean_url)
                    if len(toward_phishing) == 0 and len(toward_legitimate) == 0:
                        st.info("No input contributes to the score for this URL.")
                    else:
                        bars = pd.concat([toward_phishing, toward_legitimate],
                                         ignore_index=True).sort_values("share")
                        fig_reason = px.bar(
                            bars, x="share", y="what", color="direction", orientation="h",
                            color_discrete_map={"Pushes toward phishing": "#d62728",
                                                "Pushes toward legitimate": "#2ca02c"},
                            labels={"share": "share of the score (coefficient × value)",
                                    "what": "", "direction": ""},
                        )
                        fig_reason.update_layout(height=max(240, 34 * len(bars) + 100))
                        st.plotly_chart(fig_reason, use_container_width=True)
                        st.caption(f"Intercept (score before any input): {intercept:+.2f}")

                # This table is optional explanation only. The model extracts
                # and uses these features itself during prediction.
                with st.expander("View the 34 extracted URL features"):
                    feature_row = pd.DataFrame(
                        [extract_features(clean_url)],
                        columns=FEATURES,
                    )
                    st.dataframe(
                        feature_row.T.rename(columns={0: "Value"}),
                        use_container_width=True,
                    )

            except Exception as exc:
                st.error(f"An error occurred: {exc}")

    st.divider()
    st.caption(
        "This tool analyzes URL text and structure. It does not visit the "
        "website or guarantee that a site is safe."
    )

    if st.checkbox("Show this model's held-out test metrics"):
        with_rules, model_only = bundle["metrics_with_rules"], bundle["metrics"]
        st.write(
            f"Whole system (rules + model): accuracy **{with_rules['accuracy']:.4f}** | "
            f"precision **{with_rules['precision']:.4f}** | recall **{with_rules['recall']:.4f}** | "
            f"F1 **{with_rules['f1']:.4f}**"
        )
        st.write(
            f"Model alone: accuracy **{model_only['accuracy']:.4f}** | "
            f"precision **{model_only['precision']:.4f}** | recall **{model_only['recall']:.4f}** | "
            f"F1 **{model_only['f1']:.4f}**"
        )


# -------------------- TAB 2: BULK CHECK --------------------

with tab_bulk:
    st.subheader("Bulk check")
    st.write("Paste URLs (one per line) or upload a .txt / .csv file. Every URL is scored "
             "with the same rules and model as the Check a URL tab.")

    pasted = st.text_area("Paste URLs", height=160,
                          placeholder="https://github.com\nhttp://192.0.2.10/login")
    uploaded = st.file_uploader("Upload a file (.txt / .csv, one URL per line)", type=["txt", "csv"])

    if st.button("Check all URLs", type="primary"):
        bulk_urls = read_bulk_urls(pasted, uploaded)
        if not bulk_urls:
            st.warning("No URLs found - paste some URLs or upload a file.")
        else:
            results = predict_urls(model, bulk_urls, caution_threshold, allowlist)
            counts = results["verdict"].value_counts()
            st.caption(
                f"{len(results)} URL(s) checked: "
                + ", ".join(f"{int(counts.get(label, 0))} {label.lower()}"
                            for label in (PHISHING, SUSPICIOUS, LEGITIMATE))
            )
            st.dataframe(
                results,
                column_config={
                    "probability": st.column_config.ProgressColumn(
                        "phishing probability", min_value=0.0, max_value=1.0, format="%.3f"),
                },
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download results as CSV",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="url_check_results.csv",
                mime="text/csv",
            )


# -------------------- TAB 3: MODEL RESULTS --------------------

with tab_results:
    st.subheader("Evaluation of the same URL-checking system")
    st.caption(
        "These results come from the same URL-only SGD model and rules used in the "
        "Check a URL tab, evaluated on held-out domains."
    )

    metrics = bundle["metrics"]
    metrics_with_rules = bundle["metrics_with_rules"]
    test_urls = bundle["test_urls"]
    y_test = bundle["y_test"]
    predictions = bundle["predictions_with_rules"]   # whole-system predictions (rules + model)
    probabilities = bundle["probabilities"]
    info = bundle["info"]

    metric_cols = st.columns(4)
    metric_cols[0].metric("Accuracy", f"{metrics_with_rules['accuracy']:.3f}")
    metric_cols[1].metric("Precision", f"{metrics_with_rules['precision']:.3f}")
    metric_cols[2].metric("Recall", f"{metrics_with_rules['recall']:.3f}")
    metric_cols[3].metric("F1 Score", f"{metrics_with_rules['f1']:.3f}")
    st.caption(
        f"Whole system (rules + model) on **{metrics['test_rows']:,}** held-out URLs from "
        f"**{metrics['test_domains']:,}** unseen domains. Model alone: accuracy "
        f"{metrics['accuracy']:.4f} | precision {metrics['precision']:.4f} | "
        f"recall {metrics['recall']:.4f} | F1 {metrics['f1']:.4f}."
    )

    correct = int((predictions == y_test).sum())
    incorrect = int((predictions != y_test).sum())
    st.write(f"Test URLs: **{len(y_test):,}** · Correct: **{correct:,}** · Incorrect: **{incorrect:,}**")
    st.write(
        f"Training rows after legitimate-URL augmentation: "
        f"**{metrics['training_rows_after_augmentation']:,}** · "
        f"Test domains: **{metrics['test_domains']:,}**"
    )

    st.divider()
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        x=["Legitimate", "Phishing"],
        y=["Legitimate", "Phishing"],
        labels={"x": "Predicted Label", "y": "Actual Label", "color": "Count"},
    )
    fig_cm.update_layout(
        title="URL-checking System Confusion Matrix (rules + model)",
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
    )
    st.plotly_chart(fig_cm, use_container_width=True)
    st.caption(
        "TN: legitimate correctly classified · TP: phishing correctly classified · "
        "FP: legitimate incorrectly flagged · FN: phishing missed"
    )

    st.divider()
    st.subheader("Threshold trade-off")
    st.write(
        "The same held-out probabilities scored at different flagging thresholds. "
        "Lower threshold means more URLs flagged: recall rises, precision falls. "
        "The vertical lines mark the two thresholds in use."
    )
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    tradeoff = pd.DataFrame([
        {
            "threshold": float(t),
            "precision": precision_score(y_test, probabilities >= t, zero_division=0),
            "recall": recall_score(y_test, probabilities >= t, zero_division=0),
            "F1": f1_score(y_test, probabilities >= t, zero_division=0),
        }
        for t in thresholds
    ])
    fig_trade = px.line(
        tradeoff, x="threshold", y=["precision", "recall", "F1"], markers=True,
        labels={"value": "score on held-out URLs", "variable": "metric",
                "threshold": "flag threshold"},
    )
    fig_trade.add_vline(x=PHISHING_THRESHOLD, line_dash="dash",
                        annotation_text=f"phishing {PHISHING_THRESHOLD:.2f}")
    fig_trade.add_vline(x=caution_threshold, line_dash="dot",
                        annotation_text=f"caution {caution_threshold:.2f}")
    st.plotly_chart(fig_trade, use_container_width=True)
    st.caption(
        f"Caution threshold {caution_threshold:.2f} chosen on {info['validation_rows']:,} "
        f"validation URLs from unseen domains: precision {bundle['caution_metrics']['precision']:.4f}, "
        f"recall {bundle['caution_metrics']['recall']:.4f} there. Flagged = Phishing or Suspicious."
    )

    st.divider()
    st.subheader("Rules that run before the model")
    st.write(
        "Two transparent rules are checked before the model scores a URL (see url_rules.py): "
        "an allow-list of well-known domains, and a look-alike rule for hosts such as "
        "github.com.evil.example. On the held-out test URLs:"
    )
    rule_table = pd.DataFrame([
        {
            "Rule": rule,
            "Test URLs decided": counts["legitimate"] + counts["phishing"],
            "of which legitimate": counts["legitimate"],
            "of which phishing": counts["phishing"],
        }
        for rule, counts in bundle["rule_stats"].items()
    ])
    st.table(rule_table)
    changes = bundle["rule_changes"]
    st.caption(
        f"The rules overrode the model on {changes['changed']} test URL(s): "
        f"{changes['fixed']} became correct, {changes['broke']} became wrong. Most allow-listed "
        f"domains do not appear in the dataset sample, so the rules' effect shows on real-world "
        f"URLs rather than in these test numbers."
    )

    st.divider()
    st.subheader("Manual test set (trusted_domains.txt)")
    st.write("The expectations from trusted_domains.txt scored against the whole system. "
             "'Depends on context' entries are not scored.")
    tests = load_manual_tests(MANUAL_TESTS)
    manual_table = predict_urls(model, [u for _, _, u in tests], caution_threshold, allowlist)
    manual_table.insert(1, "expected", [e for _, e, _ in tests])
    manual_table["outcome"] = [outcome(e, v)
                               for e, v in zip(manual_table["expected"], manual_table["verdict"])]
    scored = manual_table[manual_table["outcome"] != "not scored"]
    manual_cols = st.columns(3)
    manual_cols[0].metric("Expectations met",
                          f"{int((scored['outcome'] == 'met').sum())} of {len(scored)}")
    manual_cols[1].metric("Missed", f"{int((scored['outcome'] == 'missed').sum())}")
    manual_cols[2].metric("Not scored (context)",
                          f"{int((manual_table['outcome'] == 'not scored').sum())}")
    st.dataframe(
        manual_table[["url", "expected", "probability", "verdict", "decided by", "outcome"]],
        column_config={
            "probability": st.column_config.ProgressColumn(
                "probability", min_value=0.0, max_value=1.0, format="%.3f"),
        },
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Feature Importance")
    st.write(
        "Absolute SGD coefficient magnitudes are shown as an indication of "
        "which input features have stronger influence in this linear model. "
        "They are not proof of causation."
    )

    # FeatureUnion combines character TF-IDF columns first, then the 34
    # structural columns. Get names in that same order to align with coef_.
    feature_union = model.named_steps["features"]
    char_vectorizer = dict(feature_union.transformer_list)["characters"]
    character_names = char_vectorizer.get_feature_names_out().tolist()
    all_feature_names = character_names + FEATURES
    coefficients = model.named_steps["classifier"].coef_[0]

    if len(all_feature_names) == len(coefficients):
        importance_df = pd.DataFrame({
            "Feature": all_feature_names,
            "Importance": abs(coefficients),
            "Feature Type": (
                ["Character TF-IDF"] * len(character_names)
                + ["URL structure"] * len(FEATURES)
            ),
        })
        importance_df = importance_df.nlargest(15, "Importance").sort_values("Importance")
        fig_importance = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            color="Feature Type",
            orientation="h",
            title="Top 15 Model Coefficients by Absolute Magnitude",
        )
        fig_importance.update_layout(
            xaxis_title="Absolute coefficient magnitude",
            yaxis_title="Input feature",
        )
        st.plotly_chart(fig_importance, use_container_width=True)
    else:
        st.info("Could not align model coefficients with feature names for this run.")

    st.divider()
    st.subheader("Test a Random Held-Out URL")
    st.write(
        "Choose a URL from the held-out test set and compare the system's "
        "verdict with its known dataset label."
    )

    if st.button("Test Random URL"):
        index = random.randrange(len(test_urls))
        sample_url = str(test_urls.iloc[index])
        actual = int(y_test.iloc[index])
        result = predict_urls(model, [sample_url], caution_threshold, allowlist).iloc[0]
        probability = float(result["probability"])

        st.markdown("**Selected URL:**")
        st.code(sample_url)
        st.metric("Phishing Probability", f"{probability * 100:.2f}%")

        actual_text = "Phishing" if actual == 1 else "Legitimate"
        st.write(f"Actual label: **{actual_text}**")
        st.write(f"Verdict: **{result['verdict']}** (decided by: {result['decided by']})")

        flagged = result["verdict"] in (PHISHING, SUSPICIOUS)
        if flagged == (actual == 1):
            st.success("Correct on this test example (flagged matches the label).")
        else:
            st.warning("Incorrect on this test example (flagged does not match the label).")

    st.divider()
    with st.expander("About this evaluation"):
        st.write(
            f"Dataset: `{info['data_file']}` - 50,000 rows after cleaning "
            f"({metrics['train_rows']:,} training / {metrics['test_rows']:,} test, split by domain). "
            f"Trained {info['trained_at']} with scikit-learn {info['scikit_learn_version']}; "
            f"saved model file: `models/url_sgd_model.joblib` (retrained automatically when the "
            f"data or the model code changes)."
        )
