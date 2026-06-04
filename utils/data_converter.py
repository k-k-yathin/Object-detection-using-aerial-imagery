import os
from PIL import Image

def convert_visdrone_to_yolo(visdrone_dir, output_dir):
    """
    Converts VisDrone annotations to YOLO format.
    VisDrone Format: bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion
    YOLO Format: class_id x_center y_center width height (normalized)
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    images_dir = os.path.join(visdrone_dir, 'images')
    annotations_dir = os.path.join(visdrone_dir, 'annotations')

    if not os.path.exists(images_dir) or not os.path.exists(annotations_dir):
        print(f"Error: Could not find images or annotations in {visdrone_dir}")
        return

    for anno_file in os.listdir(annotations_dir):
        if not anno_file.endswith('.txt'):
            continue
        
        img_name = anno_file.replace('.txt', '.jpg')
        img_path = os.path.join(images_dir, img_name)
        
        if not os.path.exists(img_path):
            continue

        with Image.open(img_path) as img:
            width, height = img.size

        with open(os.path.join(annotations_dir, anno_file), 'r') as f:
            lines = f.readlines()

        yolo_lines = []
        for line in lines:
            parts = line.strip().split(',')
            if len(parts) < 8:
                continue

            # VisDrone categories: 0:ignored, 1:pedestrian, 2:people, 3:bicycle, 4:car, 5:van, 6:truck, 7:tricycle, 8:awning-tricycle, 9:bus, 10:motor, 11:others
            # Adjusting categories (subtracting 1 to start from 0, filtering out ignored and others if needed)
            cat_id = int(parts[5])
            if cat_id == 0 or cat_id == 11:
                continue
            
            # Map VisDrone to 0-indexed YOLO (1-10 -> 0-9)
            yolo_cat = cat_id - 1
            
            left, top, w, h = map(float, parts[:4])
            
            # Convert to center coords and normalize
            x_center = (left + w / 2) / width
            y_center = (top + h / 2) / height
            w_norm = w / width
            h_norm = h / height
            
            yolo_lines.append(f"{yolo_cat} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

        with open(os.path.join(output_dir, anno_file), 'w') as f:
            f.write('\n'.join(yolo_lines))

    print(f"Conversion complete. Files saved to {output_dir}")

if __name__ == "__main__":
    # Example usage
    # convert_visdrone_to_yolo('data/VisDrone2019-DET-train', 'data/labels/train')
    pass
