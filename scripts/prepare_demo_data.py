"""
Builds demo data so federated training can be shown on one laptop.

Real FedSolace clients train on the messages a user has labelled in the chat
app. One laptop has one user, so for a demo this script gives every simulated
client its own database, filled from two public datasets:

1. dair-ai/emotion on Hugging Face: short English messages, each labelled
   with one of six emotions. This is the dataset the project's emotion model
   was trained on. Almost every message in it has the form "i feel ...".
2. EmpatheticDialogues (Rashkin et al., 2019, Facebook AI Research): for each
   of 32 emotions, people wrote a short description of a situation in which
   they felt it, in ordinary language. Only these situation descriptions are
   used, not the dialogues. Licence: CC BY-NC 4.0 (non-commercial use only).

Both are used because a model trained only on "i feel ..." sentences learns
that pattern and reads ordinary chat messages worse than before.

What the script does:
1. Downloads both datasets ("train" and "test" parts).
2. Turns the emotion into a sentiment label, the same labels the sentiment
   model uses: 1 = positive, 0 = negative (see SOURCES below). Emotions that
   can be either, such as "surprise" or "nostalgic", are left out.
3. Gives each client a different mix, so no client sees every kind of message:
   half of its messages from each dataset, 60% negative and 40% positive,
   where 70% of a client's negative messages come from one group of emotions
   (client 1: sadness, client 2: anger, client 3: fear, then repeating).
   No message is given to two clients.
4. Writes each client's messages, encrypted, to client_data/client_<n>.db
   (the same tables the chat app uses).
5. Writes a test set for the server to fl-server/eval_data/test.json, half
   from each dataset's "test" part, which no client trains on.

Run from the project root:
    python scripts/prepare_demo_data.py --clients 3
"""

import argparse
import hashlib
import json
import os
import random
import sys
import tarfile
import urllib.request

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from dotenv import load_dotenv

from common import storage
from common.crypto_utils import encrypt_text, lookup_key

CLIENT_DATA_DIR = os.path.join(project_root, "client_data")
DOWNLOAD_DIR = os.path.join(CLIENT_DATA_DIR, "downloads")
EVAL_DATA_DIR = os.path.join(project_root, "fl-server", "eval_data")

EMOTION_REPO = "dair-ai/emotion"
EMOTION_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]  # label ids 0..5 in the dataset

SITUATIONS_NAME = "EmpatheticDialogues"
SITUATIONS_URL = "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz"
SITUATIONS_SHA256 = "56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d"

NEGATIVE_GROUPS = ["sadness", "anger", "fear"]

# For each dataset: which emotions count as negative (by group) and which as positive.
SOURCES = {
    EMOTION_REPO: {
        "negative": {"sadness": ["sadness"], "anger": ["anger"], "fear": ["fear"]},
        "positive": ["joy", "love"],
        # left out: surprise
    },
    SITUATIONS_NAME: {
        "negative": {
            "sadness": ["sad", "lonely", "devastated", "disappointed", "guilty", "ashamed", "embarrassed"],
            "anger": ["angry", "annoyed", "furious", "disgusted", "jealous"],
            "fear": ["afraid", "terrified", "anxious", "apprehensive"],
        },
        "positive": ["excited", "proud", "grateful", "impressed", "hopeful", "confident", "joyful", "content", "prepared"],
        # left out: surprised, anticipating, nostalgic, sentimental, caring, faithful, trusting
    },
}


def load_emotion_split(split: str) -> list:
    """dair-ai/emotion: downloads one split and returns a list of (text, emotion name)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(EMOTION_REPO, f"split/{split}-00000-of-00001.parquet", repo_type="dataset")
    table = pq.read_table(path)
    return [(row["text"], EMOTION_NAMES[row["label"]]) for row in table.to_pylist()]


def download_situations() -> str:
    """Downloads the EmpatheticDialogues archive once, checks it, and returns the folder with its files."""
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    archive = os.path.join(DOWNLOAD_DIR, "empatheticdialogues.tar.gz")
    if not os.path.exists(archive):
        urllib.request.urlretrieve(SITUATIONS_URL, archive)
    digest = hashlib.sha256()
    with open(archive, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SITUATIONS_SHA256:
        os.remove(archive)
        raise SystemExit("The downloaded EmpatheticDialogues file is not the expected one. Run the script again.")
    folder = os.path.join(DOWNLOAD_DIR, "empatheticdialogues")
    os.makedirs(folder, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for name in ("train.csv", "test.csv"):
            target = os.path.join(folder, name)
            if not os.path.exists(target):
                with tar.extractfile(f"empatheticdialogues/{name}") as src, open(target, "wb") as dst:
                    dst.write(src.read())
    return folder


def load_situations_split(folder: str, split: str) -> list:
    """
    EmpatheticDialogues: returns one (situation text, emotion name) per conversation.
    The file has one line per utterance: conv_id, utterance_idx, emotion, situation, ...
    Commas inside a text are written as _comma_, so a plain split on "," is right.
    """
    seen = {}
    with open(os.path.join(folder, f"{split}.csv"), encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 4 or parts[0] in seen:
                continue
            text = " ".join(parts[3].replace("_comma_", ",").split())
            if text:
                seen[parts[0]] = (text, parts[2])
    return list(seen.values())


def make_pools(rows: list, spec: dict, rng: random.Random) -> dict:
    """Shuffled pools of texts: one per negative group, and one for positive."""
    pools = {}
    for group, emotions in spec["negative"].items():
        pools[group] = [(text, emotion) for text, emotion in rows if emotion in emotions]
    pools["positive"] = [(text, emotion) for text, emotion in rows if emotion in spec["positive"]]
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def take(pool: list, count: int, what: str) -> list:
    if len(pool) < count:
        raise SystemExit(f"Not enough '{what}' messages in the dataset for this many clients.")
    taken = pool[:count]
    del pool[:count]
    return taken


def build_client_rows(index: int, source: str, pools: dict, count: int) -> list:
    """Picks one client's messages from one dataset. index starts at 0. Returns (text, emotion, label, source)."""
    dominant = NEGATIVE_GROUPS[index % len(NEGATIVE_GROUPS)]
    others = [g for g in NEGATIVE_GROUPS if g != dominant]
    n_negative = round(count * 0.6)
    n_positive = count - n_negative
    n_dominant = round(n_negative * 0.7)
    n_other_first = (n_negative - n_dominant) // 2
    n_other_second = n_negative - n_dominant - n_other_first

    rows = []
    for group, n in [(dominant, n_dominant), (others[0], n_other_first), (others[1], n_other_second)]:
        rows += [(text, emotion, 0, source) for text, emotion in take(pools[group], n, f"{source}: {group}")]
    rows += [(text, emotion, 1, source) for text, emotion in take(pools["positive"], n_positive, f"{source}: positive")]
    return rows


def build_test_rows(source: str, rows: list, count: int, rng: random.Random) -> list:
    """A test set from one dataset's test part, with the same 60/40 split as the clients."""
    spec = SOURCES[source]
    negative_emotions = [e for emotions in spec["negative"].values() for e in emotions]
    negative = [(text, emotion, 0, source) for text, emotion in rows if emotion in negative_emotions]
    positive = [(text, emotion, 1, source) for text, emotion in rows if emotion in spec["positive"]]
    rng.shuffle(negative)
    rng.shuffle(positive)
    n_negative = round(count * 0.6)
    if len(negative) < n_negative or len(positive) < count - n_negative:
        raise SystemExit(f"Not enough test messages in {source}.")
    return negative[:n_negative] + positive[:count - n_negative]


def write_client_db(index: int, rows: list, encryption_key: str) -> str:
    """Writes one client's encrypted database and returns its path."""
    db_path = os.path.join(CLIENT_DATA_DIR, f"client_{index + 1}.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    storage.init_db(db_path)
    user_name = f"demo_client_{index + 1}"
    user_key = lookup_key(user_name, encryption_key)
    encrypted_reply = encrypt_text("(demo data: no reply)", encryption_key)
    conn = storage.get_db_connection(db_path)
    conn.executemany(
        "INSERT INTO chat_history (user_id, encrypted_message, encrypted_reply, user_key, encrypted_meta) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (
                encrypt_text(user_name, encryption_key),
                encrypt_text(text, encryption_key),
                encrypted_reply,
                user_key,
                encrypt_text(json.dumps({
                    "label": label,
                    "label_source": "dataset",
                    "dataset": source,
                    "emotion": emotion,
                }), encryption_key),
            )
            for text, emotion, label, source in rows
        ],
    )
    conn.commit()
    conn.close()
    return db_path


def main():
    parser = argparse.ArgumentParser(description="Build demo data for federated training.")
    parser.add_argument("--clients", type=int, default=3, help="number of simulated clients (default 3)")
    parser.add_argument("--per-client", type=int, default=400, help="messages per client (default 400)")
    parser.add_argument("--test-size", type=int, default=600, help="messages in the server's test set (default 600)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    load_dotenv(os.path.join(project_root, ".env"))
    encryption_key = os.getenv("ENCRYPTION_KEY")
    if not encryption_key:
        raise SystemExit("ENCRYPTION_KEY is not set in .env")

    rng = random.Random(args.seed)
    os.makedirs(CLIENT_DATA_DIR, exist_ok=True)
    os.makedirs(EVAL_DATA_DIR, exist_ok=True)

    print(f"Downloading {EMOTION_REPO} ...")
    train = {EMOTION_REPO: load_emotion_split("train")}
    test = {EMOTION_REPO: load_emotion_split("test")}
    print(f"Downloading {SITUATIONS_NAME} ...")
    folder = download_situations()
    train[SITUATIONS_NAME] = load_situations_split(folder, "train")
    test[SITUATIONS_NAME] = load_situations_split(folder, "test")

    # Clients take from shuffled pools without overlap
    pools = {source: make_pools(train[source], SOURCES[source], rng) for source in SOURCES}

    for name in os.listdir(CLIENT_DATA_DIR):
        if name.startswith("client_") and name.endswith(".db"):
            os.remove(os.path.join(CLIENT_DATA_DIR, name))

    sources = list(SOURCES)
    per_source = [args.per_client // len(sources)] * len(sources)
    per_source[0] += args.per_client - sum(per_source)
    for index in range(args.clients):
        rows = []
        for source, count in zip(sources, per_source):
            rows += build_client_rows(index, source, pools[source], count)
        rng.shuffle(rows)
        db_path = write_client_db(index, rows, encryption_key)
        negative = sum(1 for row in rows if row[2] == 0)
        by_source = {source: sum(1 for row in rows if row[3] == source) for source in sources}
        print(f"Client {index + 1}: {len(rows)} messages ({negative} negative, {len(rows) - negative} positive), "
              f"mostly {NEGATIVE_GROUPS[index % len(NEGATIVE_GROUPS)]} among the negative ones, "
              f"{by_source} -> {os.path.relpath(db_path, project_root)}")

    test_per_source = [args.test_size // len(sources)] * len(sources)
    test_per_source[0] += args.test_size - sum(test_per_source)
    test_rows = []
    for source, count in zip(sources, test_per_source):
        test_rows += build_test_rows(source, test[source], count, rng)
    rng.shuffle(test_rows)
    test_path = os.path.join(EVAL_DATA_DIR, "test.json")
    with open(test_path, "w") as f:
        json.dump({
            "source": f"{EMOTION_REPO} and {SITUATIONS_NAME} (test parts, half each)",
            "label_map": {"0": "negative", "1": "positive"},
            "examples": [
                {"text": text, "label": label, "emotion": emotion, "source": source}
                for text, emotion, label, source in test_rows
            ],
        }, f, indent=1)
    negative = sum(1 for row in test_rows if row[2] == 0)
    print(f"Server test set: {len(test_rows)} messages ({negative} negative, {len(test_rows) - negative} positive) "
          f"-> {os.path.relpath(test_path, project_root)}")


if __name__ == "__main__":
    main()
