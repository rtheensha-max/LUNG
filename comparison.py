import matplotlib.pyplot as plt

# Model results
models = ["EfficientNetB0", "ResNet50"]
accuracy = [93.82, 96.36]
loss = [0.1812, 0.0928]

# Accuracy comparison
plt.figure(figsize=(8, 5))
plt.bar(models, accuracy)
plt.title("Model Accuracy Comparison")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(accuracy):
    plt.text(i, value + 0.5, f"{value:.2f}%", ha="center")

plt.tight_layout()
plt.savefig("results/model_accuracy_comparison.png")
plt.show()

# Loss comparison
plt.figure(figsize=(8, 5))
plt.bar(models, loss)
plt.title("Model Loss Comparison")
plt.ylabel("Test Loss")

for i, value in enumerate(loss):
    plt.text(i, value + 0.005, f"{value:.4f}", ha="center")

plt.tight_layout()
plt.savefig("results/model_loss_comparison.png")
plt.show()

print("Model comparison completed!")
print(f"EfficientNetB0 Accuracy: {accuracy[0]}%")
print(f"ResNet50 Accuracy: {accuracy[1]}%")
print("Accuracy difference:", round(accuracy[1] - accuracy[0], 2), "percentage points")