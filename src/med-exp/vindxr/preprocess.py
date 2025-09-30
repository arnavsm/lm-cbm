import os
import pickle
from PIL import Image
import pydicom
from tqdm import tqdm

DATA_DIR = "/DATA/arnav/vindxr"
TRAIN_DIR = os.path.join(DATA_DIR, "train")        # Original DICOMs
OUTPUT_IMG_DIR = os.path.join(DATA_DIR, "images") # Where PNGs will be saved
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

TRAIN_PKL_PATH = os.path.join(DATA_DIR, "preprocessed/train.pkl")

# Step 1: Convert DICOM -> PNG in images/
for f in tqdm(os.listdir(TRAIN_DIR)):
    if f.endswith(".dicom"):
        dicom_path = os.path.join(TRAIN_DIR, f)
        png_path = os.path.join(OUTPUT_IMG_DIR, f.replace(".dicom", ".png"))
        try:
            ds = pydicom.dcmread(dicom_path, force=True)
            img = Image.fromarray(ds.pixel_array).convert("RGB")
            img.save(png_path)
        except Exception as e:
            print(f"Failed to convert {dicom_path}: {e}")

# Step 2: Update train.pkl paths to point to images/
with open(TRAIN_PKL_PATH, "rb") as f:
    train_data = pickle.load(f)

# Update paths
for item in train_data:
    if item["img_path"].endswith(".dicom"):
        item["img_path"] = item["img_path"].replace(".dicom", ".png")

# Save back
with open(TRAIN_PKL_PATH, "wb") as f:
    pickle.dump(train_data, f)

print("Training images converted to PNG in images/ and pickle paths updated!")