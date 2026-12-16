import tensorflow as tf
from preprocessing import test_ds

# Load trained ResNet50 model
model = tf.keras.models.load_model(
    "models/resnet50_best.keras"
)

# Evaluate model using test dataset
test_loss, test_accuracy = model.evaluate(test_ds)

print("\nResNet50 Test Results")
print("----------------------")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")