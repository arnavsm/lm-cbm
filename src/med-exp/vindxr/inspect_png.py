import os
import pickle
from PIL import Image
from tqdm import tqdm

# --- Paths ---
DATA_DIR = "/DATA/arnav/vindxr"
PKL_FILES = [
    os.path.join(DATA_DIR, "preprocessed/train.pkl"),
    os.path.join(DATA_DIR, "preprocessed/val.pkl"),
]
IMAGES_DIR = os.path.join(DATA_DIR, "images")

def check_pickle_images(pkl_path):
    print(f"\nChecking {pkl_path}...")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    broken_samples = []

    for item in tqdm(data):
        img_path = os.path.join("/DATA/arnav", item["img_path"])
        if not img_path.endswith(".png"):
            broken_samples.append((item["id"], img_path, "Not PNG"))
            continue
        if not os.path.exists(img_path):
            broken_samples.append((item["id"], img_path, "File missing"))
            continue
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            broken_samples.append((item["id"], img_path, f"Failed to open: {e}"))

    if broken_samples:
        print(f"\nFound {len(broken_samples)} broken/missing samples in {pkl_path}:")
        for sid, path, reason in broken_samples:
            print(f"  {sid}: {path} -> {reason}")
    else:
        print(f"All samples in {pkl_path} are valid PNGs and can be opened!")

# Run check for all pickle files
for pkl_file in PKL_FILES:
    check_pickle_images(pkl_file)