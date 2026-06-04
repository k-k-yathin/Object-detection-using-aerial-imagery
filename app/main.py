import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import sys
import pandas as pd
import time

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.detector import AerialDetector

# Page config
st.set_page_config(
    page_title="SkyNet | Aerial Object Detection",
    page_icon="🛰️",
    layout="wide"
)

# Premium Custom Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    .main-header {
        font-size: 3rem;
        font-weight: 600;
        background: -webkit-linear-gradient(#00f2fe, #4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        color: #94a3b8;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        background: rgba(255, 255, 255, 0.08);
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        border: none;
        padding: 0.6rem 1rem;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        box-shadow: 0 0 15px rgba(79, 172, 254, 0.4);
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Sidebar
    st.sidebar.image("https://img.icons8.com/clouds/200/drone.png", width=100)
    st.sidebar.title("SkyNet Dashboard")
    st.sidebar.markdown("---")
    
    # Model Selection
    st.sidebar.subheader("🚀 Model Configuration")
    model_type = st.sidebar.selectbox("Base Architecture", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "Custom weights"])
    
    if model_type == "Custom weights":
        model_path = st.sidebar.text_input("Model Path", "models/weights/best.pt")
    else:
        model_path = model_type

    conf_threshold = st.sidebar.slider("Confidence Level", 0.0, 1.0, 0.35)
    iou_threshold = st.sidebar.slider("IOU Threshold", 0.0, 1.0, 0.45)

    # Main Content
    st.markdown('<h1 class="main-header">SkyNet AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced Aerial Intelligence & Multi-Object Detection</p>', unsafe_allow_html=True)

    # Initialize Detector
    @st.cache_resource
    def load_detector(path):
        return AerialDetector(path)
    
    try:
        detector = load_detector(model_path)
    except Exception as e:
        st.error(f"Initialization Failed: {e}")
        return

    # Tabs
    tab1, tab2 = st.tabs(["Analyze Image", "Analytics Hub"])

    with tab1:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 📥 Source Feed")
            uploaded_file = st.file_uploader("Drop image here...", type=["jpg", "jpeg", "png"])
            
            if uploaded_file:
                input_img = Image.open(uploaded_file)
                st.image(input_img, caption="Input Stream", use_container_width=True)
                
                if st.button("EXECUTE ANALYSIS"):
                    # Process
                    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                    opencv_image = cv2.imdecode(file_bytes, 1)
                    
                    with st.spinner("Decoding aerial pattern..."):
                        start_time = time.time()
                        results = detector.model.predict(opencv_image, conf=conf_threshold, iou=iou_threshold)
                        end_time = time.time()
                        
                        annotated_img = detector.draw_detections(opencv_image, results)
                        annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                        
                        st.session_state['last_result'] = {
                            'image': annotated_img_rgb,
                            'boxes': results[0].boxes,
                            'time': end_time - start_time,
                            'count': len(results[0].boxes)
                        }
                        st.balloons()

        with col2:
            st.markdown("### 📡 AI Output")
            if 'last_result' in st.session_state:
                res = st.session_state['last_result']
                st.image(res['image'], caption=f"Detection Active | {res['count']} objects found", use_container_width=True)
                
                # Metrics
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown(f'<div class="metric-card"><h4>Inference</h4><h2>{res["time"]:.3f}s</h2></div>', unsafe_allow_html=True)
                with m2:
                    st.markdown(f'<div class="metric-card"><h4>Density</h4><h2>{res["count"]}</h2></div>', unsafe_allow_html=True)
            else:
                st.info("Awaiting input stream...")

    with tab2:
        if 'last_result' in st.session_state:
            res = st.session_state['last_result']
            boxes = res['boxes']
            
            st.markdown("### 📊 Distribution Analysis")
            
            if len(boxes) > 0:
                # Class mapping
                cls_counts = {}
                for box in boxes:
                    label = detector.model.names[int(box.cls[0])]
                    cls_counts[label] = cls_counts.get(label, 0) + 1
                
                df = pd.DataFrame(list(cls_counts.items()), columns=['Class', 'Frequency'])
                
                c1, c2 = st.columns([1, 2])
                with c1:
                    st.dataframe(df, hide_index=True)
                with c2:
                    st.bar_chart(df.set_index('Class'))
                
                # Full Detection Log
                with st.expander("Show Detailed Detection Log"):
                    log_data = []
                    for box in boxes:
                        log_data.append({
                            "Class": detector.model.names[int(box.cls[0])],
                            "Confidence": f"{float(box.conf[0]):.2%}",
                            "Coordinates": f"{box.xyxy[0].tolist()}"
                        })
                    log_df = pd.DataFrame(log_data)
                    st.table(log_df)
                    
                    # Download Report
                    csv = log_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Detection Report (CSV)",
                        data=csv,
                        file_name='aerial_detection_report.csv',
                        mime='text/csv',
                    )
            else:
                st.warning("Empty scan result.")
        else:
            st.info("Run analysis to generate reports.")

if __name__ == "__main__":
    main()
