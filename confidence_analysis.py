import tensorflow as tf
import numpy as np
from preprocessing import test_ds

# Load trained ResNet50 model
model = tf.keras.models.load_model("models/resnet50_best.keras")

# Class names
classes = [
    "Adenocarcinoma",
    "Normal",
    "Squamous Cell Carcinoma"
]

# Get one batch from test dataset
images, labels = next(iter(test_ds))

# Predict
predictions = model.predict(images, verbose=0)

# Analyze first image
probabilities = predictions[0]

predicted_index = np.argmax(probabilities)
predicted_class = classes[predicted_index]

# Calculate confidence
confidence = np.max(probabilities) * 100

# Calculate uncertainty using entropy
entropy = -np.sum(
    probabilities * np.log(probabilities + 1e-10)
)

normalized_entropy = entropy / np.log(len(classes))
uncertainty = normalized_entropy * 100

# Display results
print("\nCONFIDENCE & UNCERTAINTY ANALYSIS")
print("---------------------------------")

print("Predicted Class:", predicted_class)
print(f"Model Confidence: {confidence:.2f}%")

print("\nClass Probabilities:")

for i, class_name in enumerate(classes):
    print(f"{class_name}: {probabilities[i] * 100:.2f}%")

print(f"\nUncertainty Score: {uncertainty:.2f}%")