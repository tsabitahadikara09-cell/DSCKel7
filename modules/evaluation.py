import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score
)

def evaluate_model(model, X, y, class_names=None):
    names = class_names or ["MEL", "NV", "BKL"]
    probabilities = model.predict(X, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    labels = list(range(len(names)))
    report_dict = classification_report(
        y, predictions, labels=labels, target_names=names,
        zero_division=0, output_dict=True
    )
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, labels=labels, average="macro", zero_division=0),
        "recall": recall_score(y, predictions, labels=labels, average="macro", zero_division=0),
        "f1": f1_score(y, predictions, labels=labels, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y, predictions, labels=labels),
        "report": report_dict,
        "predictions": predictions,
    }
