# Local Object Detection with Faster R-CNN Model
A lightweight Python utility that leverages PyTorch and Torchvision to detect objects in images. It uses a ResNet-50 backbone with a Feature Pyramid Network (FPN) to provide high-accuracy detections right out of the box.

## Project Structure
Image analysis/
├── image-analysis.py: The core detection script.
├── images/: Directory for input images (default).
├── requirements.txt: packages requirements to run the project
├── README.md: Discribe the project
└── objects_local.jpg: Output file showing all detections.
├── people_local.jpg: Output file showing only detected persons.



## How it works

-	Model Loading: The script downloads (on first run) and loads the Faster R-CNN model into memory.

-	Preprocessing: Images are converted to RGB and transformed into tensors compatible with the ResNet backbone.

-	Inference: The model runs in eval() mode without gradient tracking to save memory and speed up processing.

-	Filtering: Results are filtered using a confidence threshold of 0.5 to reduce "ghost" detections.

-	Drawing: The PIL.ImageDraw module renders cyan bounding boxes and labels onto copies of the original image.