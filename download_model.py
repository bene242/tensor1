import os
import tarfile
import tempfile
import shutil
import urllib.request


def download_and_extract_model(model_url: str, target_saved_model_dir: str) -> bool:
    """Download a tar.gz model from `model_url` and extract its `saved_model` folder
    into `target_saved_model_dir`.

    Returns True on success, False otherwise.
    """
    tmpdir = tempfile.mkdtemp(prefix="tf_model_")
    try:
        tar_path = os.path.join(tmpdir, "model.tar.gz")
        print(f"Downloading model from {model_url} ...")
        urllib.request.urlretrieve(model_url, tar_path)

        print("Extracting archive...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=tmpdir)

        # Find the extracted saved_model directory
        for root, dirs, files in os.walk(tmpdir):
            if "saved_model" in dirs:
                src = os.path.join(root, "saved_model")
                dest_parent = os.path.dirname(target_saved_model_dir)
                os.makedirs(dest_parent, exist_ok=True)
                # If target exists, remove it first
                if os.path.exists(target_saved_model_dir):
                    shutil.rmtree(target_saved_model_dir)
                shutil.move(src, target_saved_model_dir)
                print(f"SavedModel moved to {target_saved_model_dir}")
                return True

        print("Could not locate a 'saved_model' directory inside the downloaded archive.")
        return False
    except Exception as e:
        print(f"Error downloading or extracting model: {e}")
        return False
    finally:
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass


if __name__ == "__main__":
    # Example usage
    URL = (
        "http://download.tensorflow.org/models/object_detection/"
        "ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.tar.gz"
    )
    TARGET = "ssd_mobilenet_v2_fpnlite_320x320/saved_model"
    download_and_extract_model(URL, TARGET)
