# FedSolace: Privacy-Preserving Mental Health Chatbot

A mental health support chatbot that reads mood on the user's own device and improves its sentiment model with federated learning, so messages are never collected for training.

> FedSolace is a support and self-check tool. It does not diagnose and does not replace professional care.
> In India, call **112** in an emergency, or **Tele-MANAS** on **14416** (free, 24x7) to talk to a trained counsellor.

## 🌟 Features

- **Chat**: short replies from Google Gemini that follow the conversation, or replies written on the device
- **Mood reading**: sentiment and emotion are read on the device by two DistilBERT models
- **Safety check**: messages about suicide or self-harm get a fixed reply with helpline numbers, never a generated one
- **Self-check**: PHQ-9 (depression) and GAD-7 (anxiety) questionnaires
- **Accounts**: each person logs in and sees only their own conversation. A demo mode opens the app without a login
- **Federated learning**: clients share model weights, not messages (Flower, FedAvg)
- **Optional protections for training**: differential privacy and secure aggregation
- **Dashboard**: shows the results the server measured on its own test set after every round

## 🚀 Quick Start

### Prerequisites
- Python 3.12 (the version this was tested with)
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/harshita2213/FedSolace.git
   cd FedSolace
   ```

2. **Set up a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in:
   - `ENCRYPTION_KEY`: the file shows the command that generates one
   - `GEMINI_API_KEY`: from https://ai.google.dev/. Leave it empty to run without Gemini.
   - `GEMINI_FALLBACK_MODELS` (optional): models to ask when the main one is out of quota, too slow or failing
   - `DEMO_MODE=true` (optional): the chat app opens without a login, as one shared demo account

## 🚦 Running the Application

Use one terminal for each part, with the virtual environment active, starting from the project folder.

### 1. Backend API
```bash
cd mental-health-api
uvicorn main:app --reload
```

### 2. Chat app
```bash
cd chatbot-ui
streamlit run app.py
```
Open http://localhost:8501 and create an account. With `DEMO_MODE=true` in `.env` it opens straight into the chat.

Start the chat app and the dashboard from their own folders, as shown: each reads its colours and font from the `.streamlit/config.toml` file there.

### 3. Dashboard
```bash
cd monitor-dashboard
streamlit run dashboard.py --server.port 8502
```

## 🤝 Federated Training

### Try it on one laptop

1. Build the demo data (once):
   ```bash
   python scripts/prepare_demo_data.py --clients 3
   ```
   This gives each simulated client its own encrypted database with different messages, and gives the server a separate test set. The messages come from two public datasets, **not from real users**:
   - [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion): short messages, almost all of the form "i feel ...". See the dataset card for its terms of use.
   - [EmpatheticDialogues](https://github.com/facebookresearch/EmpatheticDialogues) (Rashkin et al., 2019): short descriptions of everyday situations. Only these descriptions are used. Licence: CC BY-NC 4.0, non-commercial use only.

2. Start the server:
   ```bash
   python fl-server/server.py --clients 3 --rounds 3
   ```

3. Start each client in its own terminal:
   ```bash
   python federated-learning-node/client.py --client-id 1
   python federated-learning-node/client.py --client-id 2
   python federated-learning-node/client.py --client-id 3
   ```

### Train on this device's own messages

```bash
python federated-learning-node/client.py
```
Only messages the user has labelled are used. The label comes from the thumbs up / thumbs down under a reply in the chat app. At least 5 labelled messages are needed.

### What happens in a round

1. The server sends the current model to every client.
2. Each client trains it on its own messages (80% for training, 20% kept to check the result).
3. Each client sends back weights. FedAvg averages them, weighted by the number of training messages.
4. The server tests the new model on its test set and on 60 hand-written everyday messages (`fl-server/everyday_check.json`), and writes the numbers for the dashboard.

After the last round, the model replaces `saved_models/federated_model.pt` only if two things hold: its test accuracy is at least that of the model the run started from, and it reads at least as many of the everyday messages correctly. The chatbot then loads it for the next message. A model that tests worse is saved as `rejected_model.pt` and is not used.

### Optional protections

| Option | What it does |
|---|---|
| `--dp-clipping-norm C` | Limits the size (L2 norm) of each client's update to C |
| `--dp-noise-multiplier Z` | Adds Gaussian noise with standard deviation Z x C / clients to the averaged weights |
| `--secure-aggregation` | Clients mask their updates, so the server sees only the sum |

### Measured results

Run on 16 December 2026 with the demo data: 3 clients with 320 training messages each (half from each dataset), 3 rounds, started from the original model. The server tested on 600 messages no client trained on, and on the 60 everyday messages.

| | Original model | After federated training |
|---|---|---|
| Test accuracy (600 messages) | 82.0% | **90.7%** |
| dair-ai/emotion part (300 messages) | 79.3% | 91.0% |
| EmpatheticDialogues part (300 messages) | 84.7% | 90.3% |
| Everyday messages read correctly | 56 of 60 | 58 of 60 |

Why two datasets and a second check: an earlier run trained only on dair-ai/emotion. On the test set above that model scores 88.0% overall, but only 82.3% on the EmpatheticDialogues part, which is below the original model, and it reads only 50 of the 60 everyday messages correctly. It had learned the "i feel ..." pattern. The approval rule now rejects a model like that.

The runs below were measured earlier the same day on that first version of the demo data (dair-ai/emotion only, where the original model scores 78.0%). They show what the optional protections cost. They were not repeated on the current data.

| Run | Rounds | Test accuracy | Passed the test-accuracy rule? |
|---|---|---|---|
| Federated training | 3 | 92.5% | Yes |
| With secure aggregation | 3 | 92.5% | Yes |
| With differential privacy, noise multiplier 0.0003 | 3 | 91.5% | Yes |
| With differential privacy, noise multiplier 0.01 | 1 | 84.8% | Yes |
| With differential privacy, noise multiplier 0.1 | 1 | 46.7% | No, rejected |
| With differential privacy, noise multiplier 1.0 | 1 | 54.0% | No, rejected |

The differential privacy runs used a clipping norm of 1.0. One round without it reaches 88.8%.

## 🔒 Privacy: what is and is not protected

- Messages, replies, mood labels and questionnaire answers are stored encrypted in SQLite with Fernet (AES-128-CBC with HMAC-SHA256). The key is in `.env` on the same device.
- Passwords are stored as salted scrypt hashes. Login sessions end after 7 days. Usernames and timestamps are not encrypted.
- **Gemini sees message text.** With Gemini on, the text of a message is sent to Google to write the reply, together with up to 6 recent exchanges that Gemini already answered, so the reply can follow the conversation. Email addresses, links and phone-style numbers are removed first, but names and other details are not. The switch **Keep messages on this device** in the chat app, or `LOCAL_ONLY=true` in `.env`, stops this.
- Crisis messages, and messages sent while the switch was on, are never sent to Gemini, not even later as part of the recent conversation.
- In federated training, clients send weights and a few numbers (how many messages, accuracy, loss), never messages.
- The connections between the parts use plain HTTP and gRPC on the local machine. Add TLS before running them on different machines.

## ⚠️ Known limits

- The crisis check is a list of phrases in English and a few in Hindi. It can miss messages and can flag harmless ones.
- The demo data is short public English messages, not real mental health conversations. Results on it do not show how the model would do with real users.
- The mood reading can be wrong, most often on very short messages, messages that need the earlier conversation to make sense, and Hindi or Hinglish (both mood models are English models). When the two models are unsure or disagree, the app shows the reading as "not sure" and the on-device reply does not assume a mood.
- The everyday-message check is 60 hand-written messages. It is a sanity check, not a benchmark.
- EmpatheticDialogues is licensed CC BY-NC 4.0, so demo data built from it is for non-commercial use.
- A free Gemini API key has a small daily limit per model. On the key used in development, Google's limit was 20 requests a day for `gemini-3.5-flash` (16 December 2026). When a model is out of quota or slow, the backend asks the models in `GEMINI_FALLBACK_MODELS`. If none answers, the reply is written on the device.
- Differential privacy: no privacy budget (epsilon) is computed. With 3 clients, the noise levels that keep the model useful (0.01 and below in the table) are too small to count as strong protection. Stronger noise needs many more clients.
- Secure aggregation is a simplified version of the protocol by Bonawitz et al. (2017). It trusts the server to pass the keys on honestly, skips the round if a client drops out, and needs at least 3 clients to hide clients from each other.

## 🏗️ Project Structure

```
FedSolace/
├── chatbot-ui/               # Streamlit chat app (.streamlit/ holds its theme, static/ its font)
├── common/                   # Shared code: encryption, storage, safety, reply style, models, secure aggregation
├── federated-learning-node/  # Flower client
├── fl-server/                # Flower server and the everyday-message check
├── mental-health-api/        # FastAPI backend
├── monitor-dashboard/        # Training dashboard
├── scripts/                  # Demo data builder
├── tests/                    # Unit tests
├── .env.example
└── requirements.txt
```

## 🧪 Tests

```bash
python -m unittest discover -s tests -v
```

## 🤝 Contributing

Contributions are welcome. Please open an issue or a pull request.

## 📄 License

This project is licensed under the MIT License.

## 📧 Contact

For any questions or feedback, please open an issue or contact the maintainers.
