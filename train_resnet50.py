import tensorflow as tf
from models.resnet50_model import create_resnet50_model
from preprocessing import train_ds, val_ds

# Create ResNet50 model
model = create_resnet50_model()

# Save the best model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/resnet50_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[checkpoint]
)

print("ResNet50 training completed!")