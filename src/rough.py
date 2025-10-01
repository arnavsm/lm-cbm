import pickle

# pkl_path = "/DATA/arnav/vindxr/preprocessed/val.pkl"
# with open(pkl_path, "rb") as f:
#     data = pickle.load(f)

# print("Number of instances in test:", len(data))

# train_pkl_path = "/DATA/arnav/vindxr/preprocessed/train.pkl"
# with open(train_pkl_path, "rb") as f:
#     train_data = pickle.load(f)
# print(train_data[0])
# print("Number of instances in train:", len(train_data))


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

import pickle
import os

BBOX_PKL_PATH = "/DATA/arnav/vindxr/preprocessed/bboxes.pkl"

# Load the pickle
with open(BBOX_PKL_PATH, "rb") as f:
    bboxes = pickle.load(f)

# Total images with bounding boxes
print(f"Total images with bounding boxes: {len(bboxes)}\n")

# Inspect one image
example_image_id = list(bboxes.keys())[0]
print(f"Example image ID: {example_image_id}")
print("Concepts with bounding boxes in this image:")
for concept, boxes in bboxes[example_image_id].items():
    print(f"  {concept}: {boxes}")

# Optionally, inspect first 5 images
print("\nFirst 5 images summary:")
for img_id in list(bboxes.keys())[:5]:
    print(f"{img_id}:")
    for concept, boxes in bboxes[img_id].items():
        print(f"  {concept}: {boxes}")
    print("-"*30)