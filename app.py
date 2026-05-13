import streamlit as st
import io
from PIL import Image, ImageDraw
from azure.cognitiveservices.vision.computervision import ComputerVisionClient
from azure.cognitiveservices.vision.computervision.models import VisualFeatureTypes
from msrest.authentication import CognitiveServicesCredentials

# --- Azure Setup ---
SUBSCRIPTION_KEY = "<your_subscription_key>"
ENDPOINT = "<your_endpoint_url>"

computervision_client = ComputerVisionClient(ENDPOINT, CognitiveServicesCredentials(SUBSCRIPTION_KEY))

def prepare_image_for_azure(uploaded_file):
    """Compresses the image if it exceeds Azure's 4MB limit."""
    img = Image.open( uploaded_file)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img.thumbnail((1920, 1920)) 
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG', quality=85)
    img_byte_arr.seek(0)
    return img_byte_arr, img

# --- Page Configuration ---
st.set_page_config(
    page_title="Azure Image Analyzer",
    layout="wide", # Uses the full width of the screen
    initial_sidebar_state="expanded"
)

# --- Custom CSS for better styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        font-weight: bold;
    }
    .caption-box {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #118ab2;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.header("About the App")
    st.write("This application leverages **Microsoft Azure Cognitive Services** to extract rich information from your images.")
    st.divider()
    st.subheader("Capabilities:")
    st.write("- **Image Captioning:** Generates a human-readable description of the photo.")
    st.write("- **Face Detection:** Locates faces and draws bounding boxes.")
    st.divider()
    st.caption("Powered by Azure Computer Vision API")

# --- Main App UI ---
st.title("Azure Image Analyzer")
st.markdown("Upload a high-resolution photo to automatically generate a descriptive caption and pinpoint faces.")

# File Uploader
uploaded_file = st.file_uploader("Select an image from your device", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Create two columns for a side-by-side layout
    col_image, col_results = st.columns([1, 1], gap="large")
    
    with col_image:
        st.subheader("Image Preview")
        st.image(uploaded_file, use_container_width=True)
        analyze_button = st.button("Analyze Photo", type="primary")

    if analyze_button:
        with st.spinner("Processing image via Azure..."):
            try:
                image_stream, pil_image = prepare_image_for_azure(uploaded_file)
                features = [VisualFeatureTypes.description, VisualFeatureTypes.faces]
                analysis = computervision_client.analyze_image_in_stream(image_stream, visual_features=features)

                with col_results:
                    st.subheader("Analysis Results")
                    
                    # --- 1. Caption Section ---
                    st.markdown("#### Primary Description")
                    if len(analysis.description.captions) == 0:
                        st.info("No description could be generated.")
                    else:
                        for caption in analysis.description.captions:
                            # Using custom HTML for a sleek data card
                            st.markdown(f"""
                            <div class="caption-box">
                                <h4 style="margin:0; color:#073b4c;">{caption.text.capitalize()}</h4>
                                <p style="margin:0; color:#555; font-size:14px;">Confidence Score: <b>{caption.confidence * 100:.2f}%</b></p>
                            </div>
                            """, unsafe_allow_html=True)

                    st.divider()

                    # --- 2. Face Detection Section ---
                    st.markdown("#### Face Detection")
                    if len(analysis.faces) == 0:
                        st.info("No faces were detected in this image.")
                    else:
                        st.success(f"Successfully detected {len(analysis.faces)} face(s).")
                        
                        # Draw rectangles
                        draw = ImageDraw.Draw(pil_image)
                        for face in analysis.faces:
                            rect = face.face_rectangle
                            box = [rect.left, rect.top, rect.left + rect.width, rect.top + rect.height]
                            draw.rectangle(box, outline="#ef476f", width=6)
                        
                        # Show the updated image inside an expander to keep the UI clean
                        with st.expander("View Image with Facial Bounding Boxes", expanded=True):
                            st.image(pil_image, use_container_width=True)

            except Exception as e:
                st.error(f"An error occurred during analysis: {e}")