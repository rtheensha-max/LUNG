import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report
from preprocessing import test_ds

# Load trained model
model = tf.keras.models.load_model(
    "models/efficientnet_best.keras"
)

y_true = []
y_pred = []

# Predict and collect actual labels
for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)

    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(predictions, axis=1))

# Generate classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=[
        "Adenocarcinoma",
        "Normal",
        "Squamous Cell Carcinoma"
    ],
    digits=4
)

print("\nEfficientNetB0 Classification Report\n")
print(report)

# Save report
with open(
    "results/efficientnet_classification_report.txt",
    "w"
) as file:
    file.write(report)

print("Classification report saved successfully!")