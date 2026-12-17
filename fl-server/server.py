"""
Flower server for federated aggregation (FedAvg).

This script starts a Flower server and waits for clients to connect.
It orchestrates the training rounds and aggregates the results.

After every round the server tests the global model on its own test set
(fl-server/eval_data/test.json, which no client trains on) and on a small
set of everyday chat messages (fl-server/everyday_check.json), and writes the
real numbers for the dashboard. At the end it saves the model. The chatbot
only picks the new model up if it did at least as well on both as the model
the run started from.

Options:
  --rounds 3 --clients 2          number of rounds, number of clients to wait for
  --dp-clipping-norm 1.0          differential privacy: limit the size of each client's update
  --dp-noise-multiplier 0.01      differential privacy: noise added to the average
  --secure-aggregation            clients send masked updates; the server only sees the sum
"""

import argparse
import flwr as fl
import numpy as np
import os
import json
from datetime import datetime
import torch
import sys

# --- Add project root to sys.path --- #
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from flwr.common import FitIns, GetPropertiesIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import DifferentialPrivacyClientSideFixedClipping
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import secagg
from common.fl_utils import MODEL_NAME, approval_decision, evaluate_model, get_weights, set_weights
from common.models import (
    FEDERATED_FORMAT_VERSION, FEDERATED_METADATA_PATH, FEDERATED_MODEL_DIR, FEDERATED_MODEL_PATH,
    federated_model_status,
)

# Model configuration
MODEL_DIR = FEDERATED_MODEL_DIR
MODEL_SAVE_PATH = FEDERATED_MODEL_PATH
REJECTED_MODEL_PATH = os.path.join(MODEL_DIR, "rejected_model.pt")
REJECTED_METADATA_PATH = os.path.join(MODEL_DIR, "rejected_metadata.json")
TEST_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_data", "test.json")
EVERYDAY_CHECK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "everyday_check.json")
DASHBOARD_DIR = os.path.join(project_root, "monitor-dashboard")
METRICS_PATH = os.path.join(DASHBOARD_DIR, "metrics.json")
METRICS_HISTORY_PATH = os.path.join(DASHBOARD_DIR, "metrics_history.json")
METRIC_KEYS = ["accuracy", "sensitivity", "specificity", "precision", "f1_score", "auc_roc"]


class ServerEvaluator:
    """Tests a set of weights on the server's own test set."""

    def __init__(self, test_data: dict, everyday_check: dict = None):
        self.source = test_data.get("source", "server test set")
        self.texts = [e["text"] for e in test_data["examples"]]
        self.labels = [e["label"] for e in test_data["examples"]]
        # Which dataset each test message came from, if the test set says so
        self.sources = [e.get("source") for e in test_data["examples"]]
        self.everyday = (everyday_check or {}).get("examples") or []
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def evaluate(self, ndarrays=None) -> dict:
        """Returns the metrics (with the loss) for the given weights, or for the model as loaded."""
        if ndarrays is not None:
            set_weights(self.model, ndarrays)
        loss, metrics, preds = evaluate_model(
            self.model, self.tokenizer, self.texts, self.labels, return_predictions=True
        )
        result = {**metrics, "loss": float(loss)}
        names = sorted({s for s in self.sources if s})
        if len(names) > 1:
            result["by_source"] = {}
            for name in names:
                rows = [i for i, s in enumerate(self.sources) if s == name]
                correct = sum(1 for i in rows if preds[i] == self.labels[i])
                result["by_source"][name] = {"accuracy": correct / len(rows), "num_examples": len(rows)}
        if self.everyday:
            _, _, everyday_preds = evaluate_model(
                self.model, self.tokenizer,
                [e["text"] for e in self.everyday], [e["label"] for e in self.everyday],
                return_predictions=True,
            )
            correct = sum(1 for e, p in zip(self.everyday, everyday_preds) if e["label"] == p)
            result["everyday_check"] = {"correct": correct, "total": len(self.everyday)}
        return result


def load_test_data():
    """The server's test set, or None if scripts/prepare_demo_data.py was not run."""
    if not os.path.exists(TEST_DATA_PATH):
        return None
    with open(TEST_DATA_PATH, "r") as f:
        return json.load(f)


def load_everyday_check():
    """The hand-written everyday messages, or None if the file is missing."""
    if not os.path.exists(EVERYDAY_CHECK_PATH):
        return None
    with open(EVERYDAY_CHECK_PATH, "r") as f:
        return json.load(f)


class RunRecorder:
    """Collects the real results of one training run and writes them for the dashboard."""

    def __init__(self, settings: dict, test_info: dict):
        self.run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.settings = settings
        self.test_info = test_info
        self.baseline = None        # the untouched base model on the test set
        self.server_rounds = {}     # round -> metrics on the server's test set
        self.client_rounds = {}     # round -> {"average": {...}, "clients": [...]}
        self.fit_rounds = {}        # round -> per-client training info
        self.skipped_rounds = []

    def latest_server_round(self):
        return max(self.server_rounds) if self.server_rounds else None

    def write(self, outcome: dict = None):
        """Writes metrics.json (this run) and metrics_history.json (one line per round, all runs)."""
        os.makedirs(DASHBOARD_DIR, exist_ok=True)
        latest_round = self.latest_server_round()
        if latest_round is not None:
            latest, source = self.server_rounds[latest_round], "server_test_set"
        elif self.client_rounds:
            latest_round = max(self.client_rounds)
            latest, source = self.client_rounds[latest_round]["average"], "client_validation"
        else:
            latest, source = {}, None

        summary = {key: latest.get(key) for key in METRIC_KEYS + ["loss", "by_source", "everyday_check"]}
        summary.update({
            "round": latest_round,
            "source": source,
            "timestamp": datetime.now().isoformat(),
            "run_id": self.run_id,
            "test_set": self.test_info,
            "settings": self.settings,
            "baseline": self.baseline,
            "start": self.server_rounds.get(0),
            "rounds": [
                {"round": r, **self.server_rounds[r]} for r in sorted(self.server_rounds)
            ],
            "client_validation": [
                {"round": r, **self.client_rounds[r]} for r in sorted(self.client_rounds)
            ],
            "client_training": [
                {"round": r, "clients": self.fit_rounds[r]} for r in sorted(self.fit_rounds)
            ],
            "skipped_rounds": self.skipped_rounds,
            "outcome": outcome,
        })
        with open(METRICS_PATH, "w") as f:
            json.dump(summary, f, indent=4)

        # History: keep earlier runs, replace this run's lines.
        # Lines without a "source" were written by the first version of the project,
        # which added random variation to the numbers, so they are not kept.
        history = []
        if os.path.exists(METRICS_HISTORY_PATH):
            try:
                with open(METRICS_HISTORY_PATH, "r") as f:
                    history = [h for h in json.load(f) if h.get("source") and h.get("run_id") != self.run_id]
            except (json.JSONDecodeError, OSError):
                history = []
        if self.server_rounds:
            rounds, round_source = self.server_rounds, "server_test_set"
        else:
            rounds = {r: v["average"] for r, v in self.client_rounds.items()}
            round_source = "client_validation"
        for r in sorted(rounds):
            line = {key: rounds[r].get(key) for key in METRIC_KEYS + ["loss"]}
            line.update({
                "timestamp": rounds[r].get("timestamp", datetime.now().isoformat()),
                "run_id": self.run_id, "round": r, "source": round_source,
            })
            history.append(line)
        with open(METRICS_HISTORY_PATH, "w") as f:
            json.dump(history, f, indent=4)


class ModelPersistenceStrategy(fl.server.strategy.FedAvg):
    """
    FedAvg that tests the global model on the server after every round,
    records real metrics, optionally uses secure aggregation, and saves the
    final aggregated model.
    """

    def __init__(self, *args, evaluator=None, recorder=None, local_epochs=1,
                 secure_aggregation=False, secagg_clip=0.02, start_is_base=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.evaluator = evaluator
        self.recorder = recorder
        self.local_epochs = local_epochs
        self.secure_aggregation = secure_aggregation
        self.secagg_clip = secagg_clip
        self.start_is_base = start_is_base
        self.final_parameters = None    # latest global weights, as numpy arrays
        self.round_global = None
        self.round_peer_count = 0

    def configure_fit(self, server_round, parameters, client_manager):
        """Tell the clients what to do this round."""
        instructions = super().configure_fit(server_round, parameters, client_manager)
        extra = {"server_round": server_round, "local_epochs": self.local_epochs}
        if self.secure_aggregation:
            # The masked updates are differences from these weights
            self.round_global = parameters_to_ndarrays(parameters)
            public_keys = []
            for client, _ in instructions:
                res = client.get_properties(
                    GetPropertiesIns(config={"secagg": "public_key"}), timeout=120, group_id=server_round
                )
                public_keys.append(res.properties["secagg_public_key"])
            self.round_peer_count = len(public_keys)
            extra.update({
                "secagg": True,
                "secagg_peers": secagg.join_public_keys(public_keys),
                "secagg_clip": self.secagg_clip,
            })
            print(f"🔐 [Round {server_round}] Secure aggregation: passed {len(public_keys)} public keys to the clients")
        return [(client, FitIns(fit_ins.parameters, {**fit_ins.config, **extra})) for client, fit_ins in instructions]

    def aggregate_fit(self, server_round, results, failures):
        """Aggregate fit results."""
        print("\n" + "="*70)
        print(f"⬆️  ROUND {server_round} - RECEIVING WEIGHTS FROM CLIENTS")
        print("="*70)
        print(f"✅ Clients that sent weights: {len(results)}")
        print(f"❌ Clients that failed: {len(failures)}")

        fit_info = []
        for _, fit_res in results:
            info = {"client": str(fit_res.metrics.get("client_name", "?")), "num_examples": fit_res.num_examples}
            for key in ("train_loss", "update_norm", "update_was_clipped", "secagg_clipped_fraction"):
                if key in fit_res.metrics:
                    info[key] = fit_res.metrics[key]
            fit_info.append(info)
            print(f"  {info}")
        if self.recorder:
            self.recorder.fit_rounds[server_round] = fit_info

        if self.secure_aggregation:
            if failures or len(results) != self.round_peer_count:
                # Without every client's masked update the masks do not cancel
                print(f"⚠️  [Round {server_round}] A client dropped out. The round is skipped and the model is unchanged.")
                if self.recorder:
                    self.recorder.skipped_rounds.append(server_round)
                print("="*70 + "\n")
                return None, {}
            masked = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
            weights = [int(fit_res.metrics["secagg_weight"]) for _, fit_res in results]
            mean_update = secagg.unmask_mean(masked, weights, self.secagg_clip)
            new_global = [
                (g + u).astype(g.dtype) if np.issubdtype(g.dtype, np.floating) else g
                for g, u in zip(self.round_global, mean_update)
            ]
            aggregated_parameters, aggregated_metrics = ndarrays_to_parameters(new_global), {}
            print(f"\n🔐 SECURE AGGREGATION: the server only saw masked updates and their sum")
        else:
            aggregated_parameters, aggregated_metrics = super().aggregate_fit(
                server_round, results, failures
            )

        if aggregated_parameters is not None:
            print(f"🔀 AGGREGATED WEIGHTS using FedAvg (average weighted by number of training examples)")
            print(f"[Round {server_round}] Model parameters aggregated.")

        print("="*70 + "\n")
        return aggregated_parameters, aggregated_metrics

    def evaluate(self, server_round, parameters):
        """
        Called by Flower with the global weights before round 1 and after every round
        (after any differential privacy noise has been added).
        Tests them on the server's test set.
        """
        ndarrays = parameters_to_ndarrays(parameters)
        self.final_parameters = ndarrays
        if self.evaluator is None:
            return None
        if server_round == 0 and self.start_is_base and self.recorder and self.recorder.baseline:
            metrics = dict(self.recorder.baseline)   # same weights as the baseline: no need to test twice
        else:
            metrics = self.evaluator.evaluate(ndarrays)
        metrics["timestamp"] = datetime.now().isoformat()
        if self.recorder:
            self.recorder.server_rounds[server_round] = metrics
            self.recorder.write()
        label = "start" if server_round == 0 else f"round {server_round}"
        print(f"🧪 [Server test, {label}] accuracy {metrics['accuracy']:.4f} | loss {metrics['loss']:.4f} "
              f"| sensitivity {metrics['sensitivity']:.4f} | specificity {metrics['specificity']:.4f}")
        for name, part in (metrics.get("by_source") or {}).items():
            print(f"   {name}: accuracy {part['accuracy']:.4f} on {part['num_examples']} messages")
        if metrics.get("everyday_check"):
            check = metrics["everyday_check"]
            print(f"   Everyday messages read correctly: {check['correct']} of {check['total']}")
        return metrics["loss"], {k: metrics[k] for k in METRIC_KEYS if metrics.get(k) is not None}

    def aggregate_evaluate(self, server_round, results, failures):
        """Record what each client measured on its own validation messages."""
        if not results:
            return None, {}
        aggregated_loss, _ = super().aggregate_evaluate(server_round, results, failures)
        total = sum(r.num_examples for _, r in results)
        average = {"loss": aggregated_loss}
        for key in METRIC_KEYS:
            with_key = [(r.metrics[key], r.num_examples) for _, r in results if key in r.metrics]
            if with_key:
                average[key] = sum(v * n for v, n in with_key) / sum(n for _, n in with_key)
        clients = [
            {
                "client": str(r.metrics.get("client_name", "?")),
                "num_examples": r.num_examples,
                "loss": r.loss,
                **{key: r.metrics[key] for key in METRIC_KEYS if key in r.metrics},
            }
            for _, r in results
        ]
        clients.sort(key=lambda c: c["client"])
        if self.recorder:
            self.recorder.client_rounds[server_round] = {
                "average": average, "clients": clients, "num_examples": total,
            }
            self.recorder.write()
        print(f"🎯 [Round {server_round}] Clients' own validation, weighted average accuracy: {average['accuracy']:.4f}")
        return aggregated_loss, {"accuracy": average["accuracy"]}

    def save_final_model(self):
        """
        Saves the final aggregated model.

        The model replaces saved_models/federated_model.pt (the one the chatbot
        loads) only if it is approved: after the last round the server's test
        accuracy is at least the accuracy of the model the run started from,
        and it reads at least as many of the everyday messages correctly
        (see approval_decision in common/fl_utils.py).
        Otherwise it is saved as rejected_model.pt and the chatbot keeps what it has.
        """
        if self.final_parameters is None:
            print("No aggregated model to save.")
            return None
        recorder = self.recorder
        final_round = recorder.latest_server_round() if recorder else None
        final = recorder.server_rounds.get(final_round) if final_round is not None else None
        start = recorder.server_rounds.get(0) if recorder else None

        if final is not None and start is not None and final_round == 0:
            approved, reason = False, "no round finished"
        else:
            approved, reason = approval_decision(start, final)

        metadata = {
            "saved_at": str(datetime.now()),
            "model_name": MODEL_NAME,
            "format_version": FEDERATED_FORMAT_VERSION,
            "label_map": {"0": "negative", "1": "positive"},
            "approved": approved,
            "approval_reason": reason,
            "run_id": recorder.run_id if recorder else None,
            "rounds": final_round,
            "clients": recorder.settings.get("clients") if recorder else None,
            "settings": recorder.settings if recorder else None,
            "metrics": final,
            "start_metrics": start,
            "baseline": recorder.baseline if recorder else None,
            "test_set": recorder.test_info if recorder else None,
        }
        model_path = MODEL_SAVE_PATH if approved else REJECTED_MODEL_PATH
        metadata_path = FEDERATED_METADATA_PATH if approved else REJECTED_METADATA_PATH
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            temp_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
            params_dict = zip(temp_model.state_dict().keys(), self.final_parameters)
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            torch.save(state_dict, model_path)
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=4)
            if approved:
                print(f"✅ Model approved ({reason}). Saved to {model_path}")
                print("   The chatbot will use it for the next message.")
            else:
                print(f"⚠️  Model NOT approved ({reason}). Saved to {model_path}")
                print("   The chatbot keeps the model it already has.")
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            return None
        outcome = {"approved": approved, "reason": reason, "saved_to": os.path.relpath(model_path, project_root)}
        if recorder:
            recorder.write(outcome)
        return outcome


def starting_weights():
    """
    The weights round 1 starts from: the approved federated model if there is
    one (so training continues from it), otherwise the base model.
    Returns (ndarrays, description, is_base).
    """
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    usable, reason, metadata = federated_model_status()
    if usable:
        try:
            model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location="cpu"), strict=True)
            return get_weights(model), f"approved federated model saved at {metadata.get('saved_at')}", False
        except Exception as e:
            print(f"⚠️  Could not load the saved federated model ({e}). Starting from the base model.")
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return get_weights(model), f"base model {MODEL_NAME}", True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedSolace federated learning server")
    parser.add_argument("--rounds", type=int, default=3, help="number of training rounds (default 3)")
    parser.add_argument("--clients", type=int, default=2, help="number of clients to wait for and use (default 2)")
    parser.add_argument("--local-epochs", type=int, default=1, help="passes over its data each client makes per round")
    parser.add_argument("--address", default="127.0.0.1:8080", help="address to listen on")
    parser.add_argument("--from-base", action="store_true", help="start from the base model even if a federated model is saved")
    parser.add_argument("--dp-clipping-norm", type=float, default=0.0,
                        help="differential privacy: largest allowed size (L2 norm) of one client's update. 0 = off")
    parser.add_argument("--dp-noise-multiplier", type=float, default=0.0,
                        help="differential privacy: noise added to the average is "
                             "noise_multiplier x clipping_norm / clients. Needs --dp-clipping-norm")
    parser.add_argument("--secure-aggregation", action="store_true",
                        help="clients mask their updates so the server only sees the sum")
    parser.add_argument("--secagg-clip", type=float, default=0.02,
                        help="secure aggregation: each weight change is limited to +/- this value before masking")
    args = parser.parse_args()

    if args.dp_noise_multiplier > 0 and args.dp_clipping_norm <= 0:
        parser.error("--dp-noise-multiplier needs --dp-clipping-norm")
    dp_enabled = args.dp_clipping_norm > 0

    settings = {
        "rounds": args.rounds,
        "clients": args.clients,
        "local_epochs": args.local_epochs,
        "differential_privacy": {
            "clipping_norm": args.dp_clipping_norm,
            "noise_multiplier": args.dp_noise_multiplier,
            "noise_std": args.dp_noise_multiplier * args.dp_clipping_norm / args.clients,
        } if dp_enabled else None,
        "secure_aggregation": {"clip": args.secagg_clip} if args.secure_aggregation else None,
    }

    # --- The server's test set and the starting point --- #
    test_data = load_test_data()
    evaluator = None
    test_info = None
    if test_data:
        evaluator = ServerEvaluator(test_data, load_everyday_check())
        test_info = {"source": evaluator.source, "num_examples": len(evaluator.texts)}
        print(f"🧪 Server test set: {len(evaluator.texts)} messages from {evaluator.source}")
        if evaluator.everyday:
            print(f"🧪 Everyday-message check: {len(evaluator.everyday)} hand-written messages")
    else:
        print("⚠️  No server test set found (fl-server/eval_data/test.json).")
        print("   The dashboard will show the clients' own validation numbers, and the model cannot be approved.")
        print("   To create a test set run: python scripts/prepare_demo_data.py")

    recorder = RunRecorder(settings, test_info)
    if evaluator:
        recorder.baseline = evaluator.evaluate()   # the untouched base model
        print(f"🧪 [Server test, base model] accuracy {recorder.baseline['accuracy']:.4f}")

    if args.from_base:
        os.environ["USE_FEDERATED_MODEL"] = "off"
    initial_ndarrays, start_description, start_is_base = starting_weights()
    settings["started_from"] = start_description
    print(f"Starting weights: {start_description}")

    # Define the custom strategy with model persistence and evaluation
    strategy = ModelPersistenceStrategy(
        min_available_clients=args.clients,   # Wait for this many clients to be connected
        min_fit_clients=args.clients,         # Use this many clients for training in each round
        min_evaluate_clients=args.clients,    # Use this many clients for evaluation
        initial_parameters=ndarrays_to_parameters(initial_ndarrays),
        evaluator=evaluator,
        recorder=recorder,
        local_epochs=args.local_epochs,
        secure_aggregation=args.secure_aggregation,
        secagg_clip=args.secagg_clip,
        start_is_base=start_is_base,
    )
    del initial_ndarrays

    server_strategy = strategy
    if dp_enabled:
        # Flower's own wrapper: tells the clients the clipping norm and adds
        # Gaussian noise to the aggregated weights.
        server_strategy = DifferentialPrivacyClientSideFixedClipping(
            strategy,
            noise_multiplier=args.dp_noise_multiplier,
            clipping_norm=args.dp_clipping_norm,
            num_sampled_clients=args.clients,
        )
        print(f"🔒 Differential privacy ON: clipping norm {args.dp_clipping_norm}, "
              f"noise multiplier {args.dp_noise_multiplier} "
              f"(noise std {settings['differential_privacy']['noise_std']:.6f} per weight)")
    if args.secure_aggregation:
        print(f"🔐 Secure aggregation ON: weight changes limited to ±{args.secagg_clip} before masking")

    # Start the Flower server (use 127.0.0.1 instead of 0.0.0.0 for Windows compatibility)
    print(f"Starting Flower server on {args.address}: {args.rounds} rounds, waiting for {args.clients} clients")

    fl.server.start_server(
        server_address=args.address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=server_strategy,
    )

    # Save the final model after training completes
    print("Training completed. Saving final aggregated model...")
    strategy.save_final_model()
    print("Server finished.")
