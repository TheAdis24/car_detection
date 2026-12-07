import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Detekce aut z dronu", layout="wide")
st.title('Detekce aut v obrazku')

prah = st.sidebar.slider('Prah spolehlivosti (Confidence)', 0.1, 1.0, 0.25, 0.05)

@st.cache_data
def load_model():
    model = YOLO('yolov8n.pt')
    return model

model = load_model()

upload_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if upload_file is not None:
    image = Image.open(upload_file)

    result = model.predict(image, conf=prah, classes=[2, 5, 7])

    car_count = len(result[0].boxes)
    st.metric('Count of cars detected', car_count)

    image_with_detections = result[0].plot()[:, :, ::-1]
    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Original Image')
        st.image(image, width='stretch')
    with col2:
        st.subheader('Image with Detections')
        st.image(image_with_detections, width='stretch')


