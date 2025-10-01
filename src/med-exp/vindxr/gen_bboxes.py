# generate_bboxes.py

import pandas as pd
import pickle
import os
from collections import defaultdict

# ----------------------------
# Configuration
# ----------------------------
DATA_DIR = "/DATA/arnav/vindxr"
ANNOT_DIR = os.path.join(DATA_DIR, "annotations")

TRAIN_CSV = os.path.join(ANNOT_DIR, "annotations_train.csv")
TEST_CSV = os.path.join(ANNOT_DIR, "annotations_test.csv")

OUTPUT_BBOX_PKL = os.path.join(DATA_DIR, "preprocessed", "bboxes.pkl")

CONCEPT_LABELS = [
    'Aortic enlargement', 'Atelectasis', 'Calcification', 'Cardiomegaly', 
    'Clavicle fracture', 'Consolidation', 'Edema', 'Emphysema', 
    'Enlarged PA', 'ILD', 'Infiltration', 'Lung Opacity', 
    'Lung cavity', 'Lung cyst', 'Mediastinal shift', 'Nodule/Mass', 
    'Pleural effusion', 'Pleural thickening', 'Pneumothorax', 
    'Pulmonary fibrosis', 'Rib fracture', 'Other lesion'
]

# ----------------------------
# Helper function to process CSV
# ----------------------------
def process_annotations(csv_path):
    df = pd.read_csv(csv_path)
    bbox_dict = dict()  # standard dict
    
    for _, row in df.iterrows():
        image_id = row['image_id']
        concept = row['class_name']
        if concept not in CONCEPT_LABELS:
            continue
        
        # Skip rows without bounding boxes
        if pd.isna(row['x_min']) or pd.isna(row['y_min']) or pd.isna(row['x_max']) or pd.isna(row['y_max']):
            continue
        
        x_min = float(row['x_min'])
        y_min = float(row['y_min'])
        x_max = float(row['x_max'])
        y_max = float(row['y_max'])
        
        if image_id not in bbox_dict:
            bbox_dict[image_id] = dict()
        if concept not in bbox_dict[image_id]:
            bbox_dict[image_id][concept] = []
        
        bbox_dict[image_id][concept].append([x_min, y_min, x_max, y_max])
    
    return bbox_dict

# ----------------------------
# Process both train and test
# ----------------------------
print("Processing train annotations...")
train_bboxes = process_annotations(TRAIN_CSV)

print("Processing test annotations...")
test_bboxes = process_annotations(TEST_CSV)

# Merge both dictionaries
all_bboxes = train_bboxes.copy()
for img_id, concept_boxes in test_bboxes.items():
    if img_id not in all_bboxes:
        all_bboxes[img_id] = dict()
    for concept, boxes in concept_boxes.items():
        if concept not in all_bboxes[img_id]:
            all_bboxes[img_id][concept] = []
        all_bboxes[img_id][concept].extend(boxes)

# ----------------------------
# Save as pickle
# ----------------------------
os.makedirs(os.path.join(DATA_DIR, "preprocessed"), exist_ok=True)
with open(OUTPUT_BBOX_PKL, "wb") as f:
    pickle.dump(all_bboxes, f)

print(f"Saved bounding boxes pickle to {OUTPUT_BBOX_PKL}")
print(f"Total images with bounding boxes: {len(all_bboxes)}")