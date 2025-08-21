import os
import urllib.request
from pathlib import Path

def download_file(url: str, destination: Path):
    """Download a file from URL to the destination path."""
    print(f"Downloading {url}...")
    try:
        urllib.request.urlretrieve(url, destination)
        print(f"Successfully downloaded {destination}")
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False

def main():
    # Create models directory if it doesn't exist
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    # Model and class names URLs
    model_url = "https://github.com/onnx/models/raw/main/vision/object_detection_segmentation/yolov5/model/yolov5s.onnx"
    class_names_url = "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"
    
    # Download model and class names
    model_path = models_dir / "yolov5n.onnx"
    class_names_path = models_dir / "coco.names"
    
    # Only download if files don't exist
    if not model_path.exists():
        download_file(model_url, model_path)
    else:
        print(f"Model already exists at {model_path}")
    
    if not class_names_path.exists():
        download_file(class_names_url, class_names_path)
    else:
        print(f"Class names already exist at {class_names_path}")

if __name__ == "__main__":
    main()
