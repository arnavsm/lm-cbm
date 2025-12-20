import pickle



# pkl_path = "/DATA/arnav/vindxr/preprocessed/bboxe.pkl"
# with open(pkl_path, "rb") as f:
#     data = pickle.load(f)
# print(data[0])

# print("Number of instances in test:", len(data))

train_pkl_path = "/DATA/arnav/vindxr/preprocessed/train.pkl"
with open(train_pkl_path, "rb") as f:
    train_data = pickle.load(f)
print(train_data[0])
print("Number of instances in train:", len(train_data))





# concepts = pickle.load(open("datasets/coco/preprocessed/concepts.pkl","rb"))
# print(concepts[:10])
# print("\n\n\n")
# print(concepts)

# import pickle
# import json
# from pprint import pprint

# # Paths
# dataset_dir = "datasets/coco/preprocessed"
# concepts_path = f"{dataset_dir}/concepts.pkl"
# instances_path = f"{dataset_dir}/instances_train2014.json"

# # Load concepts.pkl
# with open(concepts_path, "rb") as f:
#     concepts = pickle.load(f)

# print(f"Total concepts: {len(concepts)}")
# print("First 10 concept IDs in concepts.pkl:", concepts[:10])

# # Load instances_train2014.json
# with open(instances_path, "r") as f:
#     instances_data = json.load(f)

# categories = instances_data["categories"]
# annotations = instances_data["annotations"]

# print(f"Total categories: {len(categories)}")
# print("First 5 categories:")
# pprint(categories[:5])

# print(f"Total annotations: {len(annotations)}")
# print("First 5 annotations:")
# pprint(annotations[:5])

# # Map category_id to name
# category_id_to_name = {c['id']: c['name'] for c in categories}
# print("\nExample mapping of first 5 concept IDs from concepts.pkl to names:")
# for cid in concepts[:5]:
#     print(f"{cid} -> {category_id_to_name.get(cid, 'UNKNOWN')}")





# import pickle
# import os

# BBOX_PKL_PATH = "/DATA/arnav/vindxr/preprocessed/bboxes.pkl"

# # Load the pickle
# with open(BBOX_PKL_PATH, "rb") as f:
#     bboxes = pickle.load(f)

# # Total images with bounding boxes
# print(f"Total images with bounding boxes: {len(bboxes)}\n")

# # Inspect one image
# example_image_id = list(bboxes.keys())[0]
# print(f"Example image ID: {example_image_id}")
# print("Concepts with bounding boxes in this image:")
# for concept, boxes in bboxes[example_image_id].items():
#     print(f"  {concept}: {boxes}")

# # Optionally, inspect first 5 images
# print("\nFirst 5 images summary:")
# for img_id in list(bboxes.keys())[:5]:
#     print(f"{img_id}:")
#     for concept, boxes in bboxes[img_id].items():
#         print(f"  {concept}: {boxes}")
#     print("-"*30)



# import os
# import shutil

# # --- Paths ---
# DATA_DIR = "/DATA/arnav/vindxr"
# TEST_DIR = os.path.join(DATA_DIR, "test")   # original test DICOMs
# SAMPLE_DIR = os.path.join(DATA_DIR, "sample")
# os.makedirs(SAMPLE_DIR, exist_ok=True)

# # List of failed DICOMs from your conversion logs
# failed_dicoms = [
#     "11ccd9217ba74bcc1021e91024591ba3.dicom",
#     "1205221385629d1199a6ed82fff7c18f.dicom"
# ]

# # Move failed files to sample/
# for f in failed_dicoms:
#     src_path = os.path.join(TEST_DIR, f)
#     dst_path = os.path.join(SAMPLE_DIR, f)
#     if os.path.exists(dst_path):
#         shutil.move(dst_path, src_path)
#         print(f"Moved {f} -> sample/")
#     else:
#         print(f"{f} not found in test folder")

# import os
# import shutil

# DATA_DIR = "/DATA/arnav/vindxr"
# TEST_DIR = os.path.join(DATA_DIR, "test")     # original DICOM folder
# SAMPLE_DIR = os.path.join(DATA_DIR, "sample") # where they currently are

# failed_dicoms = [
#     "11ccd9217ba74bcc1021e91024591ba3.dicom",
#     "1205221385629d1199a6ed82fff7c18f.dicom"
# ]

# for f in failed_dicoms:
#     src_path = os.path.join(SAMPLE_DIR, f)  # currently in sample/
#     dst_path = os.path.join(TEST_DIR, f)    # move back to test/
#     if os.path.exists(src_path):
#         shutil.move(src_path, dst_path)
#         print(f"Moved {f} -> test/")
#     else:
#         print(f"{f} not found in sample folder")

# import os
# import shutil

# # --- Paths ---
# DATA_DIR = "/DATA/arnav/vindxr"
# IMG_DIR = os.path.join(DATA_DIR, "images")   # PNGs
# SAMPLE_DIR = os.path.join(DATA_DIR, "sample")
# os.makedirs(SAMPLE_DIR, exist_ok=True)

# # List of failed DICOMs (from conversion)
# failed_dicoms = [
#     "11ccd9217ba74bcc1021e91024591ba3.dicom",
#     "1205221385629d1199a6ed82fff7c18f.dicom"
# ]

# # Copy corresponding PNGs to sample/
# for dicom_file in failed_dicoms:
#     png_file = dicom_file.replace(".dicom", ".png")
#     src_path = os.path.join(IMG_DIR, png_file)
#     dst_path = os.path.join(SAMPLE_DIR, png_file)
#     if os.path.exists(src_path):
#         shutil.copy(src_path, dst_path)
#         print(f"Copied {png_file} -> sample/")
#     else:
#         print(f"{png_file} not found in images folder")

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