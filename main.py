'''
Testprogram um tensorflow zu lernen
'''
import tensorflow as tf
import os
import sys
import cv2
import numpy as np

# Path to the SavedModel directory that contains the TensorFlow model files.
MODEL_DIR = "ssd_mobilenet_v2_fpnlite_320x320/saved_model"

# If the SavedModel folder is missing, try to download it automatically.
if not os.path.exists(MODEL_DIR):
    print(f"SavedModel not found at: {MODEL_DIR}")
    try:
        from download_model import download_and_extract_model
    except Exception:
        print("Downloader helper not available. Please ensure download_model.py exists.")
        sys.exit(1)

    MODEL_URL = (
        "http://download.tensorflow.org/models/object_detection/"
        "ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.tar.gz"
    )
    print("Attempting to download the model automatically (this may take a few minutes)...")
    ok = download_and_extract_model(MODEL_URL, MODEL_DIR)
    if not ok:
        print("Automatic download failed. Please download the model manually and place it at:")
        print(f"  {MODEL_DIR}")
        sys.exit(1)

# Load the SavedModel from disk. If this fails, print the error and exit.
try:
    model = tf.saved_model.load(MODEL_DIR)
except Exception as e:
    print(f"Failed to load SavedModel at '{MODEL_DIR}': {e}")
    sys.exit(1)

# Choose the inference function from the loaded model.
# Prefer the standard TensorFlow serving signature if it exists.
infer = None
if hasattr(model, 'signatures') and 'serving_default' in model.signatures:
    infer = model.signatures['serving_default']
elif callable(model):
    infer = model
else:
    infer = None

# Main function for loading an image, running inference, and showing the result.



def main():
    # Inform the user that the script has started.
    print("Hello from tensor1!")

    # Load an image from disk. This example uses 'image.jpg' in the current folder.
    image_path = 'image.jpg'
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image: {image_path}")
        return

    # Convert the OpenCV image to a TensorFlow tensor.
    # The model expects a batch dimension, so add one.
    input_tensor = tf.convert_to_tensor(image)
    input_tensor = input_tensor[tf.newaxis, ...]

    # Run inference using the loaded SavedModel.
    if infer is None:
        print("Loaded SavedModel does not expose a callable signature for inference.")
        return
    detections = infer(input_tensor)

    # Extract the reported number of detections from the model output.
    raw_num = detections.pop('num_detections')
    try:
        if hasattr(raw_num, 'numpy'):
            # TensorFlow tensor: convert to NumPy scalar and then Python int.
            num_detections = int(raw_num.numpy().item())
        else:
            # Other numeric type: convert through NumPy.
            num_detections = int(np.array(raw_num).item())
    except Exception:
        # Fallback to direct int conversion if needed.
        num_detections = int(raw_num)

    # Convert each remaining detection output to NumPy and keep only the first batch.
    converted = {}
    for key, value in detections.items():
        if hasattr(value, 'numpy'):
            arr = value.numpy()
        else:
            arr = np.array(value)

        # Some outputs may be scalars; otherwise trim to the detected object count.
        if arr.ndim == 0:
            converted[key] = arr
        else:
            converted[key] = arr[0, :num_detections]

    boxes = converted.get('detection_boxes')
    scores = converted.get('detection_scores')
    classes = converted.get('detection_classes')
    if classes is not None:
        classes = classes.astype(np.int64)
    detections = converted

    # Loop over each detection and draw a bounding box for high-confidence results.
    for i in range(num_detections):
        if scores[i] > 0.5:  # Confidence threshold for display.
            box = boxes[i]
            h, w, _ = image.shape
            y_min, x_min, y_max, x_max = box

            start_point = (int(x_min * w), int(y_min * h))
            end_point = (int(x_max * w), int(y_max * h))

            # Draw a green rectangle around the detected object.
            cv2.rectangle(image, start_point, end_point, (0, 255, 0), 2)

    # Show the image with detected bounding boxes in a window.
    cv2.imshow("Detections", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
