from ultralytics import YOLO
import os

class AerialTrainer:
    def __init__(self, model_variant='yolov8n.pt'):
        """
        Initialize the trainer with a YOLOv8 variant.
        Variants: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
        """
        self.model = YOLO(model_variant)
        self.output_dir = 'models/weights/'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def train(self, data_yaml, epochs=50, imgsz=640, batch=16, name='aerial_model'):
        """
        Start training the model.
        """
        print(f"Starting training for {epochs} epochs...")
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            name=name,
            project='models/train_runs',
            save=True
        )
        print("Training completed.")
        return results

    def evaluate(self, data_yaml):
        """
        Evaluate the model on a validation dataset.
        """
        metrics = self.model.val(data=data_yaml)
        print(f"mAP@50: {metrics.box.map50}")
        print(f"mAP@50-95: {metrics.box.map}")
        return metrics

if __name__ == "__main__":
    # Example usage:
    # trainer = AerialTrainer('yolov8s.pt')
    # trainer.train('configs/visdrone.yaml', epochs=100)
    pass
