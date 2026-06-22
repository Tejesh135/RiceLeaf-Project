import json
from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image

import tensorflow as tf
from tensorflow import keras

# Set page configuration for a premium visual feel
st.set_page_config(
    page_title="Rice Leaf Disease Detection Portal",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Constants
IMG_SIZE = (224, 224)
WORKSPACE = Path(__file__).resolve().parent
OUTPUT_DIR = WORKSPACE / "outputs"
MODEL_PATH = OUTPUT_DIR / "best_model.keras"
CLASS_MAPPING_PATH = OUTPUT_DIR / "class_mapping.json"

# Premium CSS styling for sleek layout
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        color: #1E4620;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #4A5568;
        margin-bottom: 2rem;
    }
    .card {
        background-color: #F7FAFC;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
        border-left: 5px solid #2B6CB0;
    }
    .warning-card {
        background-color: #FFF5F5;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #E53E3E;
        color: #C53030;
        margin-bottom: 1rem;
    }
    .success-card {
        background-color: #F0FFF4;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #38A169;
        color: #22543D;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model_and_labels(model_path: Path, mapping_path: Path):
    """Loads the trained model and class labels mapping file.

    Args:
        model_path (Path): Path to the saved Keras model file.
        mapping_path (Path): Path to the class mapping JSON file.

    Returns:
        tuple: (Keras Model instance, dict mapping index to label string, list of class names)
               or (None, None, None) if file is missing.
    """
    if not model_path.exists() or not mapping_path.exists():
        return None, None, None

    try:
        # Load the model
        model = keras.models.load_model(model_path)
        
        # Load the class labels mapping
        with open(mapping_path, "r") as f:
            index_mapping = json.load(f)
            
        # Reconstruct mapping from index to label string
        # If mapping is label -> index, invert it
        inverted_mapping = {int(v): k for k, v in index_mapping.items()}
        class_names = [inverted_mapping[i] for i in sorted(inverted_mapping.keys())]
        
        return model, inverted_mapping, class_names
    except Exception as e:
        st.error(f"Error loading model resources: {e}")
        return None, None, None


def preprocess_image(uploaded_file) -> np.ndarray:
    """Preprocesses an uploaded image to match the training pipeline input.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        np.ndarray: Preprocessed image batch ready for prediction.
    """
    # Open image using Pillow
    img = Image.open(uploaded_file).convert("RGB")
    # Resize to exact shape
    img_resized = img.resize(IMG_SIZE)
    # Convert to numpy array and scale to [0, 1]
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    # Add batch dimension
    img_batch = np.expand_dims(img_array, axis=0)
    return img_batch


def predict_image(model, img_batch: np.ndarray) -> np.ndarray:
    """Performs inference using the loaded Keras model.

    Args:
        model: Loaded Keras model instance.
        img_batch (np.ndarray): Preprocessed image batch.

    Returns:
        np.ndarray: Array of class probabilities.
    """
    predictions = model.predict(img_batch)
    return predictions[0]


def main():
    # Sidebar Setup
    st.sidebar.markdown(
        """
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="color: #1E4620;">🌾 RiceGuard AI</h2>
            <p style="color: #718096; font-size: 0.9rem;">Computer Vision Diagnostic Portal</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    st.sidebar.subheader("App Overview")
    st.sidebar.write(
        "This portal provides deep-learning-assisted diagnosis of rice leaf diseases "
        "using state-of-the-art Convolutional Neural Networks (CNNs). Built as a demo "
        "for academic and portfolio demonstration purposes."
    )
    
    st.sidebar.subheader("Supported Disease Classes")
    st.sidebar.markdown(
        "- 🍂 **Bacterial leaf blight**\n"
        "- 🟤 **Brown spot**\n"
        "- ⚫ **Leaf smut**"
    )
    
    st.sidebar.subheader("Model Infrastructure")
    st.sidebar.info(
        "Architecture: MobileNetV2 / EfficientNetB0 (Transfer Learning)\n\n"
        "Input Size: 224 x 224 px (RGB)\n\n"
        "Preprocessing: Scaling to [0, 1]"
    )
    
    st.sidebar.warning(
        "⚠️ **Disclaimer:** This tool is for educational and portfolio demonstration "
        "purposes. It should not be used as a final clinical decision tool for field treatments "
        "without professional agricultural expert verification."
    )
    
    # Main Panel Setup
    st.markdown('<div class="main-header">Rice Leaf Disease Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload a rice leaf image to perform instant deep learning diagnostic classification.</div>', unsafe_allow_html=True)

    # Load Model resources
    model, mapping, class_names = load_model_and_labels(MODEL_PATH, CLASS_MAPPING_PATH)

    if model is None:
        st.markdown(
            """
            <div class="warning-card">
                <h3>⚠️ Model Resources Not Found</h3>
                <p>The trained model file (<code>best_model.keras</code>) and/or class labels mapping file (<code>class_mapping.json</code>) 
                were not found under the <code>outputs/</code> folder.</p>
                <p><strong>To resolve this:</strong> Please run the training script or Jupyter Notebook first to train the model, 
                generate the weights, and export the assets to the <code>outputs/</code> directory.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Image Upload Widget
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("Select a rice leaf image file (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🖼️ Uploaded Preview")
            img = Image.open(uploaded_file)
            st.image(img, use_container_width=True)

        with col2:
            st.markdown("### 🔍 Model Diagnostic Result")
            with st.spinner("Analyzing image..."):
                # Preprocess
                img_batch = preprocess_image(uploaded_file)
                # Predict
                probabilities = predict_image(model, img_batch)
                
                # Extract top prediction
                top_class_idx = np.argmax(probabilities)
                top_class_name = class_names[top_class_idx]
                top_class_prob = probabilities[top_class_idx] * 100

                st.markdown(
                    f"""
                    <div class="success-card">
                        <h2>Classified: {top_class_name}</h2>
                        <h3>Confidence Score: {top_class_prob:.2f}%</h3>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Probabilities table
                st.markdown("#### Probability Distribution")
                prob_df = pd.DataFrame({
                    "Disease Class": class_names,
                    "Confidence (%)": [p * 100 for p in probabilities]
                })
                prob_df = prob_df.sort_values(by="Confidence (%)", ascending=False).reset_index(drop=True)
                
                # Display table with formatting
                st.dataframe(
                    prob_df.style.format({"Confidence (%)": "{:.2f}%"}),
                    hide_index=True,
                    use_container_width=True
                )

                # Simple Bar Chart
                st.markdown("#### Probability Chart")
                chart_data = pd.DataFrame(
                    probabilities,
                    index=class_names,
                    columns=["Probability"]
                )
                st.bar_chart(chart_data)

    else:
        st.markdown(
            """
            <div class="card">
                <h4>💡 Instructions:</h4>
                <ol>
                    <li>Ensure the leaf is well-lit and centered in the frame.</li>
                    <li>Avoid showing fingers, shadows, or background elements other than the leaf.</li>
                    <li>Upload a PNG or JPG file. The model will automatically resize and analyze the image.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #718096; font-size: 0.85rem;'>"
        "Rice Leaf Disease Classification Portal | Built by Senior Computer Vision Architect | Portfolio Project"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
