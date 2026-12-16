import tensorflow as tf
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)
from preprocessing import test_ds

CLASS_NAMES = [
    "Adenocarcinoma",
    "Normal",
    "Squamous Cell Carcinoma"
]

# Load both trained models
resnet = tf.keras.models.load_model(
    "models/resnet50_best.keras"
)

efficientnet = tf.keras.models.load_model(
    "models/efficientnet_best.keras"
)

y_true = []
resnet_preds = []
efficientnet_preds = []
fusion_preds = []

print("Evaluating models...")

for images, labels in test_ds:
    p1 = resnet.predict(images, verbose=0)
    p2 = efficientnet.predict(images, verbose=0)

    fusion = (p1 + p2) / 2

    y_true.extend(labels.numpy())
    resnet_preds.extend(np.argmax(p1, axis=1))
    efficientnet_preds.extend(np.argmax(p2, axis=1))
    fusion_preds.extend(np.argmax(fusion, axis=1))


def evaluate(name, predictions):
    print(f"\n===== {name} =====")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        predictions,
        target_names=CLASS_NAMES,
        digits=4
    ))


evaluate("ResNet50", resnet_preds)
evaluate("EfficientNetB0", efficientnet_preds)
evaluate("Multi-Model Fusion", fusion_preds)

print("\nEvaluation Completed!")