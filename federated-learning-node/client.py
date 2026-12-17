"""
Flower client: trains the sentiment model on this device's own messages.

Each client reads one database and nothing else:
  python federated-learning-node/client.py                 this device's chat database
  python federated-learning-node/client.py --client-id 2   client_data/client_2.db (demo data)
  python federated-learning-node/client.py --db some.db    any other database

Only model weights are sent to the server. Messages never leave the client.
"""

import argparse
import flwr as fl
import json
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.optim import AdamW
import sys
import os
from sklearn.model_selection import train_test_split

# --- Add project root to sys.path to allow imports from common --- #
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# .env is read first because common.storage takes the database path from it
from dotenv import load_dotenv
load_dotenv(os.path.join(project_root, '.env'))

from common import secagg, storage
from common.crypto_utils import decrypt_text
from common.fl_utils import MAX_LENGTH, MODEL_NAME, evaluate_model, get_weights, set_weights
from flwr.supercore.differential_privacy import KEY_CLIPPING_NORM, compute_clip_model_update, get_norm

# --- Configuration --- #
ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY")
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
SPLIT_SEED = 42     # the same split every time, so results can be repeated
MIN_EXAMPLES = 5

# --- 1. Load and Decrypt Data --- #
def load_data(db_path=None, include_model_labels=False):
    """
    Loads and decrypts this client's messages and splits them into training
    and validation sets.

    A message is used only if it has a label (0 = negative, 1 = positive):
    - "user":    the user confirmed or corrected the detected sentiment in the chat app
    - "dataset": demo data written by scripts/prepare_demo_data.py
    - "model":   only with --include-model-labels: the sentiment the model itself
                 detected. This teaches the model its own answers, so it is off by default.
    """
    print("Loading and decrypting local data...")
    if not ENCRYPTION_KEY:
        print("[WARNING] ENCRYPTION_KEY not set in .env file")
        return None, None, None, None

    rows = storage.get_all_chat_rows(db_path)
    texts, labels = [], []
    sources = {}
    skipped = 0
    for row in rows:
        try:
            text = decrypt_text(row['encrypted_message'], ENCRYPTION_KEY)
            meta = json.loads(decrypt_text(row['encrypted_meta'], ENCRYPTION_KEY)) if row['encrypted_meta'] else {}
        except Exception as e:
            print(f"[DEBUG Row {row['id']}] Could not decrypt: {str(e)[:100]}")
            continue

        label, source = meta.get("label"), meta.get("label_source")
        if label not in (0, 1) and include_model_labels and meta.get("sentiment") in ("positive", "negative"):
            label, source = (1 if meta["sentiment"] == "positive" else 0), "model"
        if label not in (0, 1):
            skipped += 1
            continue
        texts.append(text)
        labels.append(label)
        sources[source] = sources.get(source, 0) + 1

    print(f"Rows in database: {len(rows)} | labelled: {len(texts)} {sources} | without a label (not used): {skipped}")
    if len(texts) < MIN_EXAMPLES:
        return None, None, None, None

    # 80% training, 20% validation. Keep the class balance when there is enough of each class.
    counts = [labels.count(0), labels.count(1)]
    stratify = labels if min(counts) >= 2 and len(texts) >= 10 else None
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=SPLIT_SEED, stratify=stratify
    )
    print(f"Training set: {len(X_train)} records | Validation set: {len(X_test)} records "
          f"| negative/positive overall: {counts[0]}/{counts[1]}")
    return X_train, X_test, y_train, y_test

# --- 2. Load Model --- #
def load_model():
    """Loads the model architecture. The server sends the weights to train from."""
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return model, tokenizer

# --- 3. Define Flower Client --- #
class MentalHealthClient(fl.client.NumPyClient):
    def __init__(self, model, tokenizer, X_train, y_train, X_test, y_test, name="client"):
        self.model = model
        self.tokenizer = tokenizer
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.name = name
        # Key pair for secure aggregation (used only if the server asks for it)
        self.secagg_private, self.secagg_public = secagg.generate_keypair()

    def get_properties(self, config):
        """The server asks for the public key before a secure-aggregation round."""
        return {"secagg_public_key": self.secagg_public, "client_name": self.name}

    def get_parameters(self, config):
        """Extract model parameters."""
        return get_weights(self.model)

    def fit(self, parameters, config):
        server_round = int(config.get("server_round", 0))
        epochs = int(config.get("local_epochs", 1))
        total_params = sum(p.size for p in parameters)
        print("\n" + "="*70)
        print(f"⬇️  ROUND {server_round}: RECEIVED {total_params:,} WEIGHTS FROM SERVER FOR LOCAL TRAINING")
        print("="*70)

        # Set model parameters from the server
        set_weights(self.model, parameters)

        # Train on the training set
        self.model.train()
        optimizer = AdamW(self.model.parameters(), lr=LEARNING_RATE)
        generator = torch.Generator().manual_seed(SPLIT_SEED + server_round)
        total_loss, steps = 0.0, 0
        for epoch in range(epochs):
            order = torch.randperm(len(self.X_train), generator=generator).tolist()
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start:start + BATCH_SIZE]
                inputs = self.tokenizer(
                    [self.X_train[i] for i in batch],
                    padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
                )
                labels = torch.tensor([self.y_train[i] for i in batch])
                optimizer.zero_grad()
                outputs = self.model(**inputs, labels=labels)
                outputs.loss.backward()
                optimizer.step()
                total_loss += outputs.loss.item()
                steps += 1

        # Free the training memory before the weights are copied
        del optimizer
        self.model.zero_grad(set_to_none=True)

        new_parameters = get_weights(self.model)
        metrics = {"client_name": self.name, "train_loss": total_loss / max(steps, 1)}
        print(f"Local training finished on {len(self.X_train)} samples "
              f"({steps} steps, average loss {metrics['train_loss']:.4f}).")

        # Differential privacy: limit how far this client's update can move the model
        clipping_norm = config.get(KEY_CLIPPING_NORM)
        if clipping_norm:
            update_norm = get_norm([n - o for n, o in zip(new_parameters, parameters)])
            compute_clip_model_update(new_parameters, parameters, float(clipping_norm))
            metrics["update_norm"] = float(update_norm)
            metrics["update_was_clipped"] = bool(update_norm > float(clipping_norm))
            print(f"🔒 Differential privacy: update norm {update_norm:.4f}, clipped to at most {float(clipping_norm):.4f}")

        # Secure aggregation: send a masked update that only makes sense when summed with the others
        if config.get("secagg"):
            peers = secagg.split_public_keys(config["secagg_peers"])
            if self.secagg_public not in peers:
                raise RuntimeError("This client's public key is not in the server's list for this round")
            clip = float(config["secagg_clip"])
            weight = min(len(self.X_train), secagg.MAX_WEIGHT)
            updates = [n - o for n, o in zip(new_parameters, parameters)]
            metrics["secagg_weight"] = weight
            metrics["secagg_clipped_fraction"] = float(secagg.clipped_fraction(updates, clip))
            masked = secagg.mask_update(
                updates, weight, clip, self.secagg_private, self.secagg_public, peers, server_round
            )
            print(f"🔐 Secure aggregation: sending a masked update (shared masks with {len(peers) - 1} other clients)")
            return masked, weight, metrics

        print(f"🚀 Sending {total_params:,} weights to the server")
        return new_parameters, len(self.X_train), metrics

    def evaluate(self, parameters, config):
        """Evaluate the global model on the local validation set."""
        set_weights(self.model, parameters)
        loss, metrics = evaluate_model(self.model, self.tokenizer, self.X_test, self.y_test)
        print(f"Evaluated the global model on {len(self.X_test)} validation samples: "
              f"accuracy {metrics['accuracy']:.4f}, loss {loss:.4f}")
        # Flower metrics must be plain values, so a missing AUC is left out
        result = {k: v for k, v in metrics.items() if v is not None}
        result["client_name"] = self.name
        return loss, len(self.X_test), result


# --- 4. Start the Client --- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedSolace federated learning client")
    parser.add_argument("--client-id", type=int, help="use client_data/client_<id>.db (demo data)")
    parser.add_argument("--db", help="path of the database to train on (default: this device's chat database)")
    parser.add_argument("--server", default="127.0.0.1:8080", help="address of the Flower server")
    parser.add_argument("--include-model-labels", action="store_true",
                        help="also train on messages whose only label is the model's own detected sentiment")
    args = parser.parse_args()

    if args.db:
        db_path, name = args.db, os.path.basename(args.db)
    elif args.client_id is not None:
        db_path, name = os.path.join(project_root, "client_data", f"client_{args.client_id}.db"), f"client_{args.client_id}"
    else:
        db_path, name = storage.DATABASE_PATH, "this_device"

    print("🧠 Federated Mental Health Client")
    print("=" * 60)
    print(f"Client: {name} | database: {db_path}")
    if not os.path.exists(db_path):
        print("❌ That database does not exist. For demo data run: python scripts/prepare_demo_data.py")
        sys.exit(1)

    torch.manual_seed(SPLIT_SEED)
    X_train, X_test, y_train, y_test = load_data(db_path, include_model_labels=args.include_model_labels)

    if not X_train:
        print(f"❌ Not enough labelled messages to train (at least {MIN_EXAMPLES} are needed).")
        print("   In the chat app, use the buttons under a reply to say whether the mood was read correctly,")
        print("   or build demo data with: python scripts/prepare_demo_data.py")
        sys.exit(1)

    model, tokenizer = load_model()
    print(f"🚀 Starting client with {len(X_train)} training examples and {len(X_test)} validation examples...")
    # Create and start the Flower client
    client = MentalHealthClient(model, tokenizer, X_train, y_train, X_test, y_test, name=name)
    fl.client.start_numpy_client(server_address=args.server, client=client)
    print("✅ Client finished its participation.")
