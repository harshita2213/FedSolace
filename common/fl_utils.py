"""
Helpers shared by the federated learning server and clients:
moving weights in and out of the model, and measuring a model on labelled text.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
MAX_LENGTH = 128
# Labels follow the base model: 0 = negative, 1 = positive.
NEGATIVE, POSITIVE = 0, 1


def get_weights(model) -> list:
    """All weights of the model as a list of numpy arrays."""
    return [val.cpu().numpy().copy() for _, val in model.state_dict().items()]


def set_weights(model, ndarrays) -> None:
    """Loads a list of numpy arrays into the model."""
    params_dict = zip(model.state_dict().keys(), ndarrays)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)


def classification_metrics(labels, preds, prob_negative) -> dict:
    """
    Metrics for a two-class sentiment model.

    The class of interest is NEGATIVE sentiment, because those are the
    messages a support tool most needs to catch:
      sensitivity = share of truly negative messages marked negative
      specificity = share of truly positive messages marked positive
      precision   = share of messages marked negative that are truly negative
      f1_score    = harmonic mean of precision and sensitivity
      auc_roc     = how well the negative-class score separates the two classes
    """
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[POSITIVE, NEGATIVE]).ravel()
    both_classes = len(set(labels.tolist())) > 1
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "sensitivity": float(recall_score(labels, preds, pos_label=NEGATIVE, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(precision_score(labels, preds, pos_label=NEGATIVE, zero_division=0)),
        "f1_score": float(f1_score(labels, preds, pos_label=NEGATIVE, zero_division=0)),
        # AUC needs both classes in the data; None means it could not be computed
        "auc_roc": float(roc_auc_score((labels == NEGATIVE).astype(int), prob_negative)) if both_classes else None,
    }


def evaluate_model(model, tokenizer, texts, labels, batch_size: int = 32, return_predictions: bool = False) -> tuple:
    """
    Returns (average loss, metrics dict) of the model on labelled texts.
    With return_predictions it returns (average loss, metrics dict, predicted labels).
    """
    model.eval()
    all_preds, all_prob_negative = [], []
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            batch_labels = torch.tensor(labels[start:start + batch_size])
            enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            outputs = model(**enc, labels=batch_labels)
            total_loss += outputs.loss.item() * len(batch_texts)
            probs = torch.softmax(outputs.logits, dim=1)
            all_prob_negative.extend(probs[:, NEGATIVE].tolist())
            all_preds.extend(torch.argmax(outputs.logits, dim=1).tolist())
    loss = total_loss / len(texts)
    metrics = classification_metrics(labels, all_preds, all_prob_negative)
    if return_predictions:
        return loss, metrics, all_preds
    return loss, metrics


def approval_decision(start: dict, final: dict) -> tuple:
    """
    Decides whether a newly trained model may replace the one the chatbot uses.
    start and final are the server's measurements before round 1 and after the
    last round. Returns (approved, reason).

    Two things must hold:
    1. Accuracy on the server's test set is at least what the run started from.
    2. If there is an everyday-message check, the new model reads at least as
       many of those messages correctly as the model the run started from.
       This catches a model that learned its training data's style and got
       worse at ordinary chat messages.
    """
    if not start or not final:
        return False, "the server has no test set, so the model could not be checked"
    if final["accuracy"] < start["accuracy"]:
        return False, (f"test accuracy {final['accuracy']:.4f} is below the starting "
                       f"accuracy {start['accuracy']:.4f}")
    reason = (f"test accuracy {final['accuracy']:.4f} is at least the starting "
              f"accuracy {start['accuracy']:.4f}")
    start_check, final_check = start.get("everyday_check"), final.get("everyday_check")
    if start_check and final_check:
        counts = (f"{final_check['correct']} of {final_check['total']} everyday messages read correctly, "
                  f"{start_check['correct']} before training")
        if final_check["correct"] < start_check["correct"]:
            return False, f"{reason}, but only {counts}"
        reason = f"{reason}; {counts}"
    return True, reason
