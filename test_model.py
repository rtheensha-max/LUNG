
import tensorflow as tf
from preprocessing import test_ds

# Load the trained model
model = tf.keras.models.load_model(
    "models/efficientnet_best.keras"
)

# Test the model
test_loss, test_accuracy = model.evaluate(test_ds)

print("\n===== EFFICIENTNETB0 TEST RESULTS =====")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")
