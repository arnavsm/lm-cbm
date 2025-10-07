import os
import pydicom
from tqdm import tqdm

DATA_DIR = "/DATA/arnav/vindxr"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

def check_dicom_sizes(folder):
    sizes = {}
    dicom_files = [f for f in os.listdir(folder) if f.endswith(".dicom")][:30]
    for f in tqdm(dicom_files):
        ds = pydicom.dcmread(os.path.join(folder, f), force=True)
        img = ds.pixel_array
        sizes[f] = img.shape  # (height, width)
    return sizes

train_sizes = check_dicom_sizes(TRAIN_DIR)
test_sizes = check_dicom_sizes(TEST_DIR)

# Example: print first 5
print("Train DICOM sizes:", list(train_sizes.items())[:5])
print("Test DICOM sizes:", list(test_sizes.items())[:5])