
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

from gradcam import generate_gradcam, overlay_gradcam


# -------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="LungGuard AI",
    page_icon="🫁",
    layout="wide"
)


# -------------------------------
# 2. CLASS NAMES
# -------------------------------

CLASSES = [
    "Adenocarcinoma",
    "Normal",
    "Squamous Cell Carcinoma"
]


# -------------------------------
# 3. MODEL PATHS
# -------------------------------

MODEL_PATHS = {
    "ResNet50": "models/resnet50_best.keras",
    "EfficientNetB0": "models/efficientnet_best.keras"
}


# -------------------------------
# 4. LOAD MODEL
# -------------------------------

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)


# -------------------------------
# 5. WEBSITE HEADER
# -------------------------------

st.title("🫁 LungGuard AI")

st.caption(
    "AI-Based Lung Cancer Detection Using CT Scan Images"
)

st.info(
    "Educational research prototype only. "
    "Not a medical diagnostic tool."
)


# -------------------------------
# 6. PROJECT INFORMATION
# -------------------------------

col1, col2 = st.columns(2)

with col1:
    st.subheader("AI Models")
    st.write("• ResNet50")
    st.write("• EfficientNetB0")

with col2:
    st.subheader("Project Status")
    st.write("Dataset: 15,000 images")
    st.write("Training: Completed")
    st.write("Confidence analysis: Completed")
    st.write("Grad-CAM: Available for ResNet50")


st.divider()


# -------------------------------
# 7. IMAGE UPLOAD
# -------------------------------

st.subheader("CT Scan Image Upload")

selected_model = st.selectbox(
    "Choose AI Model",
    ["ResNet50", "EfficientNetB0"]
)

uploaded_file = st.file_uploader(
    "Upload a CT scan image",
    type=["png", "jpg", "jpeg"]
)


# -------------------------------
# 8. IMAGE PREDICTION
# -------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded CT Scan",
        width=350
    )

    if st.button("Analyze Image"):

        try:

            with st.spinner("Analyzing CT scan image..."):

                # Load selected model
                model = load_model(
                    MODEL_PATHS[selected_model]
                )

                # Resize image
                resized = image.resize((224, 224))

                # Prepare image
                image_array = np.array(
                    resized
                ).astype("float32")

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # Predict
                probabilities = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(probabilities)
                )

                predicted_class = CLASSES[
                    predicted_index
                ]

                confidence = (
                    float(np.max(probabilities)) * 100
                )

                # Uncertainty analysis
                entropy = -np.sum(
                    probabilities *
                    np.log(probabilities + 1e-10)
                )

                uncertainty = (
                    entropy / np.log(len(CLASSES))
                ) * 100


            # -------------------------------
            # 9. PREDICTION RESULTS
            # -------------------------------

            st.divider()

            st.subheader("Model Prediction")

            st.success(
                f"Predicted class: {predicted_class}"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Confidence Score",
                    f"{confidence:.2f}%"
                )

            with col2:
                st.metric(
                    "Uncertainty Score",
                    f"{uncertainty:.2f}%"
                )


            # -------------------------------
            # 10. CLASS-WISE SCORES
            # -------------------------------

            st.subheader("Class-wise Prediction Scores")

            for i, name in enumerate(CLASSES):

                score = float(probabilities[i])

                st.write(
                    f"{name}: {score * 100:.2f}%"
                )

                st.progress(score)


            # -------------------------------
            # 11. GRAD-CAM
            # -------------------------------

            st.divider()

            st.subheader("Grad-CAM Visualization")

            if selected_model == "ResNet50":

                try:

                    heatmap = generate_gradcam(
                        model,
                        image_array,
                        target_class=predicted_index
                    )

                    gradcam_image = overlay_gradcam(
                        image,
                        heatmap
                    )

                    st.image(
                        gradcam_image,
                        caption="ResNet50 Grad-CAM Heatmap",
                        width=400
                    )

                except Exception as error:

                    st.warning(
                        f"Grad-CAM error: {error}"
                    )

            else:

                st.info(
                    "EfficientNetB0 Grad-CAM will be "
                    "added separately."
                )


            # -------------------------------
            # 12. DISCLAIMER
            # -------------------------------

            st.caption(
                "These are experimental model scores. "
                "They are not clinically validated "
                "probabilities or a medical diagnosis."
            )

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )
