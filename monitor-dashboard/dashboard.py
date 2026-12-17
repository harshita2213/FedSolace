"""
Admin dashboard for monitoring federated learning.

Every number on this page is written by the federated learning server
(fl-server/server.py) from a real test: after each round the server runs the
global model on its own test set, which no client trains on.
"""

import streamlit as st
import json
from datetime import datetime
import pandas as pd
import os

# Colours and the font are set in .streamlit/config.toml next to this file,
# so start the dashboard from this folder (see the README).
st.set_page_config(
    page_title="FedSolace dashboard",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded"
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "f1_score": "F1 Score",
    "auc_roc": "AUC-ROC",
    "sensitivity": "Sensitivity (Recall)",
    "precision": "Precision",
    "specificity": "Specificity",
}

# --- Load Model Metrics ---
def load_metrics():
    """Loads the latest run's metrics, written by the federated learning server."""
    try:
        with open(os.path.join(SCRIPT_DIR, "metrics.json"), 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def load_metrics_history():
    """Loads one line per round for every run, written by the federated learning server."""
    history_file_path = os.path.join(SCRIPT_DIR, "metrics_history.json")
    if os.path.exists(history_file_path):
        with open(history_file_path, 'r') as f:
            try:
                return json.load(f)
            except (json.JSONDecodeError, TypeError):
                st.warning("Could not read metrics history. File might be empty or corrupt.")
    return []

def show_value(value, as_percent=True):
    if value is None:
        return "n/a"
    return f"{value:.1%}" if as_percent else f"{value:.3f}"

def main():
    st.title("FedSolace: federated model monitoring")
    st.markdown("Results of federated training of the sentiment model, measured by the server")

    metrics = load_metrics()
    if not metrics or metrics.get("round") is None or not metrics.get("source"):
        st.info(
            "No federated training results yet. Start the server and the clients "
            "(see the README) and this page will fill in after the first round."
        )
        return

    from_server = metrics.get("source") == "server_test_set"
    settings = metrics.get("settings") or {}
    baseline = metrics.get("baseline") or {}
    start = metrics.get("start") or {}
    outcome = metrics.get("outcome")
    test_set = metrics.get("test_set") or {}

    # --- Latest run ---
    st.subheader("Latest training run")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rounds finished", f"{metrics['round']} of {settings.get('rounds', '?')}")
    col2.metric("Clients", settings.get("clients", "?"))
    dp = settings.get("differential_privacy")
    col3.metric("Differential privacy", "On" if dp else "Off")
    col4.metric("Secure aggregation", "On" if settings.get("secure_aggregation") else "Off")
    st.caption(f"Run {metrics.get('run_id', '?')} · last update {str(metrics.get('timestamp', ''))[:19].replace('T', ' ')}"
               f" · started from: {settings.get('started_from', '?')}")
    if dp:
        st.caption(f"Differential privacy: each client's update is limited to size {dp['clipping_norm']} "
                   f"and noise with standard deviation {dp['noise_std']:.6f} is added to every averaged weight "
                   f"(noise multiplier {dp['noise_multiplier']}). No privacy budget (epsilon) is computed.")
    if metrics.get("skipped_rounds"):
        st.warning(f"Rounds skipped because a client dropped out during secure aggregation: {metrics['skipped_rounds']}")

    if outcome:
        if outcome.get("approved"):
            st.success(f"Model approved and handed to the chatbot: {outcome.get('reason')}.", icon=":material/check_circle:")
        else:
            st.warning(f"Model not approved, the chatbot keeps its current model: {outcome.get('reason')}.", icon=":material/warning:")
    else:
        st.info("Training is in progress, or the server stopped before saving the model.")

    st.markdown("---")

    # --- Current Metrics Scorecard ---
    st.subheader("Current evaluation metrics")
    st.caption("Global model after the latest round")
    compare = start if start else baseline

    def card(column, key, as_percent=True):
        value = metrics.get(key)
        delta = None
        if value is not None and compare.get(key) is not None and metrics["round"] > 0:
            difference = value - compare[key]
            delta = f"{difference * 100:+.1f} points vs start" if as_percent else f"{difference:+.3f} vs start"
        column.metric(METRIC_LABELS[key], show_value(value, as_percent), delta=delta)

    col1, col2, col3 = st.columns(3)
    card(col1, "accuracy")
    card(col2, "f1_score", as_percent=False)
    card(col3, "auc_roc", as_percent=False)
    col4, col5, col6 = st.columns(3)
    card(col4, "sensitivity")
    card(col5, "precision")
    card(col6, "specificity")

    if from_server:
        st.info(
            f"Measured by the server on its own test set: {test_set.get('num_examples', '?')} messages from "
            f"{test_set.get('source', 'the server test set')}. No client trained on these messages."
        )
    else:
        st.warning(
            "The server has no test set, so these numbers are the average of what each client measured on its own "
            "validation messages (weighted by the number of messages)."
        )

    # --- By dataset, and the everyday-message check ---
    by_source = metrics.get("by_source") or {}
    everyday = metrics.get("everyday_check")
    if by_source or everyday:
        st.subheader("Accuracy by kind of message")
        rows = []
        for name, part in by_source.items():
            before = ((compare.get("by_source") or {}).get(name) or {}).get("accuracy")
            rows.append({
                "Messages": f"Test set: {name}",
                "Number": part["num_examples"],
                "Before training": show_value(before),
                "After the latest round": show_value(part["accuracy"]),
            })
        if everyday:
            before = compare.get("everyday_check")
            rows.append({
                "Messages": "Everyday-message check (hand-written, read correctly)",
                "Number": everyday["total"],
                "Before training": f"{before['correct']} of {before['total']}" if before else "n/a",
                "After the latest round": f"{everyday['correct']} of {everyday['total']}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("A model is approved for the chatbot only if its test accuracy and the number of everyday "
                   "messages it reads correctly are both at least what the run started from.")

    # --- Accuracy per round ---
    st.subheader("Accuracy by round (latest run)")
    rounds = metrics.get("rounds") or []
    client_rounds = metrics.get("client_validation") or []
    if rounds or client_rounds:
        table = {}
        for r in rounds:
            table.setdefault(r["round"], {})["Server test set"] = r.get("accuracy")
        for r in client_rounds:
            table.setdefault(r["round"], {})["Clients' own validation (average)"] = (r.get("average") or {}).get("accuracy")
        df_rounds = pd.DataFrame.from_dict(table, orient="index").sort_index()
        df_rounds.index.name = "Round (0 = before training)"
        st.line_chart(df_rounds)
        if rounds:
            df_table = pd.DataFrame(rounds).set_index("round")[[k for k in list(METRIC_LABELS) + ["loss"] if k in rounds[0]]]
            df_table = df_table.rename(columns={**METRIC_LABELS, "loss": "Loss"})
            df_table.index.name = "Round"
            st.dataframe(df_table.style.format("{:.4f}", na_rep="n/a"), width="stretch")
        if baseline:
            st.caption(f"Original model (before any federated training) on the same test set: "
                       f"accuracy {show_value(baseline.get('accuracy'))}.")

    # --- Clients ---
    if client_rounds:
        st.subheader("What each client measured (latest round)")
        latest = client_rounds[-1]
        df_clients = pd.DataFrame(latest.get("clients", []))
        if not df_clients.empty:
            df_clients = df_clients.rename(columns={
                "client": "Client", "num_examples": "Validation messages", "loss": "Loss", **METRIC_LABELS,
            }).set_index("Client")
            st.dataframe(df_clients.style.format("{:.4f}", subset=[c for c in df_clients.columns if c != "Validation messages"], na_rep="n/a"),
                         width="stretch")
            st.caption("Each client tests the global model on its own validation messages (20% of its data). "
                       "Only these numbers reach the server, never the messages.")

    # --- History across runs ---
    st.subheader("Accuracy over all runs")
    metrics_history = load_metrics_history()
    if metrics_history:
        df_history = pd.DataFrame(metrics_history)
        df_history['timestamp'] = pd.to_datetime(df_history['timestamp'])
        if 'accuracy' in df_history.columns:
            st.line_chart(df_history.set_index('timestamp')[['accuracy']])
            st.caption(f"{len(df_history)} measurements from {df_history['run_id'].nunique()} run(s). One point per round.")
        else:
            st.info("No accuracy data found in the history file.")
    else:
        st.info("No metrics history found. Run federated training to see a trend.")

    # --- Sidebar ---
    st.sidebar.title("About")
    st.sidebar.info(
        "This dashboard shows the results the federated learning server recorded. "
        "It reads monitor-dashboard/metrics.json and metrics_history.json, "
        "which the server rewrites after every round."
    )
    st.sidebar.title("Metric definitions")
    st.sidebar.markdown("""
    The model sorts a message into **negative** or **positive** sentiment.
    The class of interest is **negative**, because those are the messages a support tool most needs to catch.

    - **Accuracy**: Share of all messages sorted correctly.
    - **Sensitivity (Recall)**: Of all truly negative messages, the share the model marked negative.
    - **Specificity**: Of all truly positive messages, the share the model marked positive.
    - **Precision**: Of all messages the model marked negative, the share that were truly negative.
    - **F1 Score**: The harmonic mean of Precision and Sensitivity.
    - **AUC-ROC**: How well the model's score separates negative from positive messages (1.0 is perfect, 0.5 is chance).
    """)
    if st.sidebar.button("Refresh data", icon=":material/refresh:"):
        st.rerun()

    # Add a small footer
    st.markdown("---")
    st.caption("Page loaded: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

if __name__ == "__main__":
    main()
