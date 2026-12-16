
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report
from preprocessing import test_ds

# Class names in the same order as preprocessing.py
CLASSES = [
    "Adenocarcinoma",
    "Normal",
    "Squamous Cell Carcinoma"
]

MODEL_PATHS = {
    "ResNet50": "models/resnet50_best.keras",
    "EfficientNetB0": "models/efficientnet_best.keras"
}


def evaluate_model(model_name, model_path):

    print(f"\nEvaluating {model_name}...")

    # Load trained model
    model = tf.keras.models.load_model(model_path)

    y_true = []
    y_pred = []

    # Predict test dataset
    for images, labels in test_ds:

        predictions = model.predict(images, verbose=0)

        predicted_labels = np.argmax(predictions, axis=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted_labels)

    # Generate confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    print(f"\n{model_name} Confusion Matrix:")
    print(cm)

    # Classification report
    print(f"\n{model_name} Classification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=CLASSES,
            zero_division=0
        )
    )

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=20)
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        f"results/{model_name.lower()}_confusion_matrix.png"
    )

    plt.show()

    print(f"{model_name} evaluation completed!")


# Evaluate both models
for name, path in MODEL_PATHS.items():
    evaluate_model(name, path)

print("\nAll model evaluations completed!")
