import os
import pickle
from tqdm import tqdm

# --- Paths ---
DATA_DIR = "/DATA/arnav/vindxr"
PKL_FILES = [
    os.path.join(DATA_DIR, "preprocessed/train.pkl"),
    os.path.join(DATA_DIR, "preprocessed/val.pkl"),
]
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
SAMPLE_DIR = os.path.join(DATA_DIR, "sample")  # optional folder for inspection
os.makedirs(SAMPLE_DIR, exist_ok=True)

def clean_pickle(pkl_path):
    print(f"\nProcessing {pkl_path}...")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    cleaned_data = []
    removed_count = 0
    failed_dicoms = []

    for item in tqdm(data):
        # Path to PNG file
        png_path = os.path.join(IMAGES_DIR, os.path.basename(item["img_path"]))
        if os.path.exists(png_path):
            cleaned_data.append(item)
        else:
            # Check if original DICOM exists
            dicom_name = os.path.basename(item["img_path"]).replace(".png", ".dicom")
            dicom_path_train = os.path.join(TRAIN_DIR, dicom_name)
            dicom_path_test = os.path.join(TEST_DIR, dicom_name)
            removed_count += 1
            if os.path.exists(dicom_path_train) or os.path.exists(dicom_path_test):
                # Optional: copy to sample folder for inspection
                failed_dicoms.append(dicom_name)

    # Save cleaned pickle
    with open(pkl_path, "wb") as f:
        pickle.dump(cleaned_data, f)

    print(f"Removed {removed_count} samples from {pkl_path}. Remaining: {len(cleaned_data)}")
    if failed_dicoms:
        print(f"{len(failed_dicoms)} DICOMs exist but no PNG. Copied to {SAMPLE_DIR} for inspection.")
        for f in failed_dicoms:
            for src_dir in [TRAIN_DIR, TEST_DIR]:
                src_path = os.path.join(src_dir, f)
                if os.path.exists(src_path):
                    dst_path = os.path.join(SAMPLE_DIR, f)
                    try:
                        import shutil
                        shutil.copy(src_path, dst_path)
                    except Exception as e:
                        print(f"Failed to copy {src_path}: {e}")

# Run cleaning for all PKL files
for pkl_file in PKL_FILES:
    clean_pickle(pkl_file)

print("\nCleaning complete!")