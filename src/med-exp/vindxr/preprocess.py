import os
import pickle
from PIL import Image
import pydicom
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- Paths ---
DATA_DIR = "/DATA/arnav/vindxr"
TRAIN_DIR = os.path.join(DATA_DIR, "train")        # Original DICOMs
OUTPUT_IMG_DIR = os.path.join(DATA_DIR, "images")  # Where PNGs will be saved
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

TRAIN_PKL_PATH = os.path.join(DATA_DIR, "preprocessed/train.pkl")

# --- Function to convert one DICOM to PNG ---
def convert_dicom_to_png(f):
    dicom_path = os.path.join(TRAIN_DIR, f)
    png_path = os.path.join(OUTPUT_IMG_DIR, f.replace(".dicom", ".png"))

    if os.path.exists(png_path):
        return None  # Already exists, skip

    try:
        ds = pydicom.dcmread(dicom_path, force=True)
        img = ds.pixel_array.astype(np.float32)

        # MONOCHROME1 inversion
        if ds.PhotometricInterpretation == "MONOCHROME1":
            img = img.max() - img

        # Normalize to 0-255
        img = (img - img.min()) / (img.max() - img.min())
        img = (img * 255).astype(np.uint8)

        Image.fromarray(img).save(png_path)
        return None
    except Exception as e:
        return f"Failed to convert {dicom_path}: {e}"

# --- Step 1: Convert all DICOMs in parallel ---
dicom_files = [f for f in os.listdir(TRAIN_DIR) if f.endswith(".dicom")]

with ThreadPoolExecutor(max_workers=8) as executor:
    futures = {executor.submit(convert_dicom_to_png, f): f for f in dicom_files}
    for future in tqdm(as_completed(futures), total=len(dicom_files)):
        result = future.result()
        if result:  # Only print errors
            print(result)

# --- Step 2: Update train.pkl paths to point to PNGs ---
with open(TRAIN_PKL_PATH, "rb") as f:
    train_data = pickle.load(f)

for item in train_data:
    if item["img_path"].endswith(".dicom"):
        item["img_path"] = item["img_path"].replace(".dicom", ".png")

with open(TRAIN_PKL_PATH, "wb") as f:
    pickle.dump(train_data, f)

print("All training images converted to correctly normalized PNGs in 'images/' and pickle paths updated!")

# --- Step 3: Convert test DICOMs to PNG ---
TEST_DIR = os.path.join(DATA_DIR, "test")  # Original test DICOMs
TEST_PKL_PATH = os.path.join(DATA_DIR, "preprocessed/val.pkl")  # Assuming val.pkl is your test.pkl
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)  # Same images/ folder

def convert_test_dicom(f):
    dicom_path = os.path.join(TEST_DIR, f)
    png_path = os.path.join(OUTPUT_IMG_DIR, f.replace(".dicom", ".png"))

    if os.path.exists(png_path):
        return None  # Already exists, skip

    try:
        ds = pydicom.dcmread(dicom_path, force=True)
        img = ds.pixel_array.astype(np.float32)

        if ds.PhotometricInterpretation == "MONOCHROME1":
            img = img.max() - img

        img = (img - img.min()) / (img.max() - img.min())
        img = (img * 255).astype(np.uint8)

        Image.fromarray(img).save(png_path)
        return None
    except Exception as e:
        return f"Failed to convert {dicom_path}: {e}"

# List test DICOM files
test_dicom_files = [f for f in os.listdir(TEST_DIR) if f.endswith(".dicom")]

with ThreadPoolExecutor(max_workers=8) as executor:
    futures = {executor.submit(convert_test_dicom, f): f for f in test_dicom_files}
    for future in tqdm(as_completed(futures), total=len(test_dicom_files)):
        result = future.result()
        if result:
            print(result)

# --- Step 4: Update test.pkl paths to point to PNGs ---
with open(TEST_PKL_PATH, "rb") as f:
    test_data = pickle.load(f)

for item in test_data:
    if item["img_path"].endswith(".dicom"):
        item["img_path"] = item["img_path"].replace(".dicom", ".png")

with open(TEST_PKL_PATH, "wb") as f:
    pickle.dump(test_data, f)

print("All test images converted to correctly normalized PNGs in 'images/' and pickle paths updated!")

# Load val.pkl
with open(TEST_PKL_PATH, "rb") as f:
    val_data = pickle.load(f)

# Update paths from train/ to images/ only if it contains 'train/'
for item in val_data:
    if "test" in item["img_path"]:
        item["img_path"] = item["img_path"].replace("test", "images")

# Save the updated val.pkl
with open(TEST_PKL_PATH, "wb") as f:
    pickle.dump(val_data, f)

print("Updated val.pkl paths to point to 'vindxr/images/' where necessary")