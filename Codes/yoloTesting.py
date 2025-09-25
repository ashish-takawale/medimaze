import cv2
import torch
from ultralytics import YOLO
import numpy as np
import matplotlib.pyplot as plt

# Load YOLO model (Replace with your trained model path)
MODEL_PATH = r"E:\YOLO\Nodule YOLO\Nodule_YOLO_3\runs\detect\train\weights\best.pt"  # Update this with your trained YOLO model
model = YOLO(MODEL_PATH)

def detect_nodule(image_path, output_path="output.jpg", conf_threshold=0.5):
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not read the image.")
        return None, None

    # Run inference
    results = model(image)

    # Process results
    nodule_detected = False
    for result in results:
        for box in result.boxes:
            if box.conf.item() > conf_threshold:  # Confidence threshold
                nodule_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coords
                
                # Draw bounding box without label
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
    
    # Save output image
    cv2.imwrite(output_path, image)

    return image, nodule_detected

def show_image(image):
    """Display image in Jupyter Notebook."""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(8, 8))
    plt.imshow(image_rgb)
    plt.axis("off")
    plt.show()

# Provide the input image path
image_path = r"E:\YOLO\Nodule YOLO\Nodule_YOLO_3\val\images\Calcified Nodule_00147.png"  # Replace with your image path
output_path = "detected.jpg"   # Output image path

# Detect nodules
output_image, detected = detect_nodule(image_path, output_path)

# Show the result
if output_image is not None:
    if detected:
        print("✅ Nodule Detected")
    else:
        print("❌ No Nodule Detected")
    
    show_image(output_image)  # Display the output image

