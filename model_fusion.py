import tensorflow as tf
import numpy as np
from preprocessing import test_ds

# Load trained models
resnet_model = tf.keras.models.load_model(
    "models/resnet50_best.keras"
)

efficientnet_model = tf.keras.models.load_model(
    "models/efficientnet_best.keras"
)

print("Both models loaded successfully!")

# Combine predictions
correct = 0
total = 0

for images, labels in test_ds:

    # Get predictions from both models
    resnet_predictions = resnet_model.predict(
        images, verbose=0
    )

    efficientnet_predictions = efficientnet_model.predict(
        images, verbose=0
    )

    # Average the prediction probabilities
    fusion_predictions = (
        resnet_predictions + efficientnet_predictions
    ) / 2

    predicted_classes = np.argmax(
        fusion_predictions, axis=1
    )

    correct += np.sum(
        predicted_classes == labels.numpy()
    )

    total += len(labels)

accuracy = correct / total

print("\nMulti-Model Fusion Completed!")
print(f"Fusion Test Accuracy: {accuracy * 100:.2f}%")