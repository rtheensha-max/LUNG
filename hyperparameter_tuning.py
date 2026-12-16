import tensorflow as tf
from preprocessing import train_ds, val_ds

learning_rates = [0.0001, 0.00001, 0.000001]

best_accuracy = 0
best_learning_rate = None

for lr in learning_rates:
    print(f"\nTesting learning rate: {lr}")

    # Reload original model for a fair comparison
    model = tf.keras.models.load_model(
        "models/resnet50_best.keras"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=lr
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=1
    )

    loss, accuracy = model.evaluate(val_ds)

    print(f"Validation Accuracy: {accuracy * 100:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_learning_rate = lr

print("\nHyperparameter Tuning Completed!")
print("Best Learning Rate:", best_learning_rate)
print(f"Best Validation Accuracy: {best_accuracy * 100:.2f}%")