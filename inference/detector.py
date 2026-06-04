import cv2
from ultralytics import YOLO
import numpy as np

class AerialDetector:
    def __init__(self, model_path='yolov8n.pt'):
        """
        Initialize the detector with trained weigths.
        """
        self.model = YOLO(model_path)

    def detect_image(self, image, stream=False):
        """
        Run detection on a single image (path or numpy array).
        """
        results = self.model.predict(image, stream=stream)
        return results

    def draw_detections(self, image, results):
        """
        Draw bounding boxes and labels on the image.
        """
        # results is a list of Result objects from Ultralytics
        res = results[0]
        img = res.plot() # Ultralytics built-in visualization
        return img

    def run_webcam(self):
        """
        Run detection on webcam feed.
        """
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            success, frame = cap.read()
            if success:
                results = self.model(frame)
                annotated_frame = results[0].plot()
                cv2.imshow("Aerial Detection - Webcam", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                break
        cap.release()
        cv2.destroyAllWindows()

    def run_video(self, video_path, output_path='inference/output_video.mp4'):
        """
        Run detection on a video file and save output.
        """
        cap = cv2.VideoCapture(video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while cap.isOpened():
            success, frame = cap.read()
            if success:
                results = self.model(frame)
                annotated_frame = results[0].plot()
                out.write(annotated_frame)
            else:
                break
        
        cap.release()
        out.release()
        print(f"Processed video saved to {output_path}")

if __name__ == "__main__":
    # Example: detector = AerialDetector('models/weights/best.pt')
    # detector.run_webcam()
    pass
