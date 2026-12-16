
import tensorflow as tf
from models.efficientnet_model import build_efficientnet_model
from preprocessing import train_ds, val_ds

# Build the model
model = build_efficientnet_model()

# Save the best model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/efficientnet_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

# Stop if validation performance does not improve
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

# Start training
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    callbacks=[checkpoint, early_stop]
)

print("EfficientNetB0 training completed!")
