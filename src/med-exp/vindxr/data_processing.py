import pandas as pd
import pickle
import os
from tqdm import tqdm

# --- Configuration ---
# 1. Path to your CSV file
DATA_DIR = "/DATA/arnav/vindxr/physionet.org/files/vindr-cxr/1.0.0"
ANNOT_DIR = "annotations"
TRAIN_IMG_DIR = "train"
TEST_IMG_DIR = "test"
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'image_labels_train.csv')
TEST_CSV_PATH = os.path.join(DATA_DIR, 'image_labels_test.csv')
TRAIN_IMAGE_DIR = os.path.join(DATA_DIR, TRAIN_IMG_DIR)
TEST_IMAGE_DIR = os.path.join(DATA_DIR, TEST_IMG_DIR)

# 3. Name for the output pickle file
OUTPUT_PKL_PATH = 'vindr_train_data.pkl'

# --- Define Labels based on your dataset description ---

# The 22 local labels will be our CONCEPTS
# NOTE: Make sure these names EXACTLY match the column names in your CSV
CONCEPT_LABELS = [
    'Aortic enlargement', 'Atelectasis', 'Calcification', 'Cardiomegaly', 
    'Clavicle fracture', 'Consolidation', 'Edema', 'Emphysema', 
    'Enlarged PA', 'ILD', 'Infiltration', 'Lung Opacity', 
    'Lung cavity', 'Lung cyst', 'Mediastinal shift', 'Nodule/Mass', 
    'Pleural effusion', 'Pleural thickening', 'Pneumothorax', 
    'Pulmonary fibrosis', 'Rib fracture', 'Other lesion'
]

# The 6 global labels will be our final TARGET CLASSES
# This CBM setup will predict these high-level diseases
CLASS_LABELS = [
    'COPD', 'Lung tumor', 'Pneumonia', 'Tuberculosis', 
    'Other diseases', 'No finding'
]

# --- Main Script ---

print("Loading CSV data...")
df = pd.read_csv(TRAIN_CSV_PATH)

print("Aggregating labels for each unique image_id...")
# Group by image_id and take the maximum value for each label column.
# This effectively creates a union of all findings reported by different radiologists.
# If any rad saw 'Cardiomegaly' (value=1), the aggregated value will be 1.
aggregated_df = df.groupby('image_id').max()

# The CBM's CUBDataset expects a list of dictionaries. Let's build it.
data_for_pickle = []

print(f"Processing {len(aggregated_df)} unique images...")
for image_id, row in tqdm(aggregated_df.iterrows(), total=len(aggregated_df)):
    # Construct the full path to the image file
    # IMPORTANT: Adjust the extension if your files are not '.dicom'
    img_path = os.path.join(TRAIN_IMAGE_DIR, f"{image_id}.dicom")

    # Extract the concept vector (local labels) in the correct order
    attribute_label = row[CONCEPT_LABELS].values.tolist()
    
    # Extract the class vector (global labels)
    # NOTE: The original CBM code expects a single integer for the class.
    # Here, we save a multi-label vector. This will require a small change 
    # in the model's loss function later (from CrossEntropy to BCEWithLogitsLoss).
    class_label = row[CLASS_LABELS].values.tolist()

    # Create the dictionary for this image
    image_data = {
        'img_path': img_path,
        'attribute_label': attribute_label,
        'class_label': class_label
    }
    data_for_pickle.append(image_data)

print(f"\nSaving processed data to {OUTPUT_PKL_PATH}...")
with open(OUTPUT_PKL_PATH, 'wb') as f:
    pickle.dump(data_for_pickle, f)

print("Done! Your pickle file is ready.")