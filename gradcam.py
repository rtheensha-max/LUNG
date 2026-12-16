
import tensorflow as tf
import numpy as np
import cv2


def generate_gradcam(model, image_array, target_class=None):
    """Generate Grad-CAM heatmap for the ResNet50 model."""

    # Access the nested ResNet50 model
    base_model = model.get_layer("resnet50")

    # Select the final convolutional feature map
    conv_layer = base_model.get_layer("conv5_block3_out")

    # Create a model that returns feature maps and base output
    feature_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[conv_layer.output, base_model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, base_output = feature_model(
            image_array, training=False
        )

        # Pass features through the remaining classification layers
        x = base_output

        for layer in model.layers[1:]:
            x = layer(x, training=False)

        predictions = x

        if target_class is None:
            target_class = tf.argmax(predictions[0])

        class_score = predictions[:, target_class]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise ValueError("Grad-CAM gradients could not be calculated.")

    weights = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights, axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)

    return heatmap.numpy()


def overlay_gradcam(original_image, heatmap):
    """Overlay Grad-CAM heatmap on the original image."""

    heatmap = cv2.resize(heatmap, original_image.size)
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(
        heatmap, cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap, cv2.COLOR_BGR2RGB
    )

    original = np.array(original_image)

    overlay = cv2.addWeighted(
        original, 0.6, heatmap, 0.4, 0
    )

    return overlay
