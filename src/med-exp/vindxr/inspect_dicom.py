import os
import pickle
import pydicom
import numpy as np
from PIL import Image

# --- Paths ---
CLEAN_PKL = "/DATA/arnav/vindxr/preprocessed/train.pkl"  # your cleaned pickle
OUTPUT_DIR = "/DATA/arnav/vindxr/sample/sample_png"             # directory to save PNG

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Load cleaned pickle ---
with open(CLEAN_PKL, 'rb') as f:
    data = pickle.load(f)

print(f"Total available images in cleaned pkl: {len(data)}")

# --- Take the first DICOM ---
first_item = data[0]
dicom_path = os.path.join("/DATA/arnav", first_item['img_path'])
print("Inspecting:", dicom_path)

# --- Load DICOM ---
ds = pydicom.dcmread(dicom_path)
print(ds)


img = ds.pixel_array.astype(np.float32)

# --- MONOCHROME1 inversion ---
if ds.PhotometricInterpretation == "MONOCHROME1":
    img = img.max() - img

# --- Normalize to 0-255 ---
img = (img - img.min()) / (img.max() - img.min())  # scale to 0-1
img = (img * 255).astype(np.uint8)

# --- Optional resize (uncomment if needed) ---
# from PIL import Image
# img = Image.fromarray(img)
# img = img.resize((299, 299))  # for InceptionV3

# --- Save PNG ---
output_path = os.path.join(OUTPUT_DIR, first_item['id'] + ".png")
Image.fromarray(img).save(output_path)

print(f"Saved sample PNG to: {output_path}")