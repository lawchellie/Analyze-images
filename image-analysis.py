import os
import sys
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

def main():
    # Set image path
    image_file = 'images/street.jpg'
    if len(sys.argv) > 1:
        image_file = sys.argv[1]

    if not os.path.exists(image_file):
        print(f"Error: {image_file} not found.")
        return

    print(f"Loading local ML model and analyzing {image_file}...")

    # 1. Load a pre-trained Faster R-CNN model
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights)
    model.eval()  # Set to inference mode

    # 2. Prepare the image
    img = Image.open(image_file).convert("RGB")
    preprocess = weights.transforms()
    batch = [preprocess(img)]

    # 3. Run Detection
    with torch.no_grad():
        prediction = model(batch)[0]

    # 4. Filter results (Confidence > 0.5)
    labels = [weights.meta["categories"][i] for i in prediction["labels"]]
    boxes = prediction["boxes"].numpy()
    scores = prediction["scores"].numpy()

    # Separate detections for "Objects" and "People"
    detected_objects = []
    detected_people = []

    for label, box, score in zip(labels, boxes, scores):
        if score > 0.5:
            detection = {"label": label, "box": box, "score": score}
            detected_objects.append(detection)
            if label == 'person':
                detected_people.append(detection)

    # Output Results to Console
    print(f"\nDetected {len(detected_objects)} objects total.")
    print(f"Detected {len(detected_people)} people.")

    # 5. Annotate and Save
    annotate_and_save(img, detected_objects, "objects_local.jpg")
    annotate_and_save(img, detected_people, "people_local.jpg")

def annotate_and_save(image, detections, filename):
    # Create a copy to draw on
    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)
    
    for det in detections:
        box = det["box"]
        label = det["label"]
        score = det["score"]
        
        # Draw box
        draw.rectangle([(box[0], box[1]), (box[2], box[3])], outline="cyan", width=3)
        # Draw label
        draw.text((box[0], box[1] - 10), f"{label} {score:.2f}", fill="cyan")

    draw_img.save(filename)
    print(f"  Results saved in {filename}")

if __name__ == "__main__":
    main()