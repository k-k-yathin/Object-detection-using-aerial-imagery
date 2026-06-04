# Aerial Object Detection System using YOLOv8

A complete, modular solution for detecting objects in aerial imagery (pedestrians, vehicles, etc.) using Ultralytics YOLOv8 and Python.

## 🌟 Features
- **YOLOv8 Core**: High-speed, high-accuracy detection.
- **VisDrone Support**: Converter included for the VisDrone dataset format.
- **Modular Design**: Clean architecture with separate logic for training, inference, and UI.
- **Streamlit Dashboard**: User-friendly web interface for image uploads and visualization.
- **Video/Webcam Detection**: Scripts provided for real-time and file-based processing.

## 📂 Project Structure
```text
.
├── app/                # Streamlit web application
├── configs/            # Dataset YAML configurations
├── data/               # Raw and processed datasets
├── inference/          # Core detection and visualization logic
├── models/             # Saved weights (.pt files)
├── training/           # Training scripts and evaluation
├── utils/              # Data converters and helpers
├── requirements.txt    # Project dependencies
└── README.md           # Documentation
```

## 🛠️ Setup Instructions

### 1. Clone the repository
```bash
git clone <repository-url>
cd aerial-object-detection
```

### 2. Install Dependencies
It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

### 3. Data Preparation
If using the VisDrone dataset:
1. Place your dataset in `data/VisDrone`.
2. Run the converter:
```python
from utils.data_converter import convert_visdrone_to_yolo
convert_visdrone_to_yolo('data/VisDrone/train', 'data/VisDrone/train/labels')
```

### 4. Training
To train the model on your dataset:
```python
from training.trainer import AerialTrainer
trainer = AerialTrainer('yolov8s.pt')
trainer.train('configs/visdrone.yaml', epochs=50)
```

### 5. Running the Application
Launch the Streamlit dashboard:
```bash
streamlit run app/main.py
```

## 🚀 Usage

### Inference (Python Script)
```python
from inference.detector import AerialDetector
detector = AerialDetector('models/weights/best.pt')
results = detector.detect_image('path/to/aerial_image.jpg')
annotated = detector.draw_detections('path/to/aerial_image.jpg', results)
```

### Video Processing
```python
detector.run_video('input.mp4', 'output.mp4')
```

## 📈 Evaluation
Evaluation reports and metrics (mAP, Precision, Recall) are automatically generated after training and can be found in the `models/train_runs` directory.

## 📝 License
MIT License
