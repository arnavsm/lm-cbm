import pandas as pd
import pickle
import os
from tqdm import tqdm

# --- Configuration ---
DATA_DIR = "/DATA/arnav/vindxr"
ANNOT_DIR = "annotations"
TRAIN_IMG_DIR = "vindxr/images"
TEST_IMG_DIR = "vindxr/test"

TRAIN_CSV_PATH = os.path.join(DATA_DIR, ANNOT_DIR, 'image_labels_train.csv')
TEST_CSV_PATH = os.path.join(DATA_DIR, ANNOT_DIR, 'image_labels_test.csv')
TRAIN_IMAGE_DIR = os.path.join(DATA_DIR, TRAIN_IMG_DIR)
TEST_IMAGE_DIR = os.path.join(DATA_DIR, TEST_IMG_DIR)

BACKUP_TRAIN_PKL_PATH = os.path.join(DATA_DIR, 'preprocessed', 'train_full.pkl')
BACKUP_TEST_PKL_PATH = os.path.join(DATA_DIR, 'preprocessed', 'val_full.pkl')

OUTPUT_TRAIN_PKL_PATH = os.path.join(DATA_DIR, 'preprocessed', 'train.pkl')
OUTPUT_TEST_PKL_PATH = os.path.join(DATA_DIR, 'preprocessed', 'val.pkl')

# --- Define Labels ---
CONCEPT_LABELS = [
    'Aortic enlargement', 'Atelectasis', 'Calcification', 'Cardiomegaly', 
    'Clavicle fracture', 'Consolidation', 'Edema', 'Emphysema', 
    'Enlarged PA', 'ILD', 'Infiltration', 'Lung Opacity', 
    'Lung cavity', 'Lung cyst', 'Mediastinal shift', 'Nodule/Mass', 
    'Pleural effusion', 'Pleural thickening', 'Pneumothorax', 
    'Pulmonary fibrosis', 'Rib fracture', 'Other lesion'
]

CLASS_LABELS = [
    'COPD', 'Lung tumor', 'Pneumonia', 'Tuberculosis', 
    'Other diseases', 'No finding'
]

# --- Function to map multi-label to single class ---
def multi_hot_to_int_class(row, class_labels):
    for idx, label in enumerate(class_labels):
        if row[label] == 1:
            return idx
    return class_labels.index('No finding')

# --- Function to process CSV to CBM-style pickle ---
def process_csv(csv_path, img_dir, concept_labels, class_labels, is_train=True):
    df = pd.read_csv(csv_path)
    aggregated_df = df.groupby('image_id').max()
    data_for_pickle = []

    for image_id, row in tqdm(aggregated_df.iterrows(), total=len(aggregated_df)):
        # Use relative path like 'vindxr/images/filename.dicom' or 'vindxr/test/filename.dicom'
        if is_train:
            relative_path = f"vindxr/images/{image_id}.dicom"
        else:
            relative_path = f"vindxr/test/{image_id}.dicom"

        attribute_label = row[concept_labels].values.tolist()
        class_label = multi_hot_to_int_class(row, class_labels)
        data_for_pickle.append({
            'id': image_id,
            'img_path': relative_path,
            'class_label': class_label,
            'attribute_label': attribute_label,
        })
    return data_for_pickle

# --- Process train data ---
print("Processing train data...")
train_data = process_csv(TRAIN_CSV_PATH, TRAIN_IMG_DIR, CONCEPT_LABELS, CLASS_LABELS, is_train=True)
with open(BACKUP_TRAIN_PKL_PATH, 'wb') as f:
    pickle.dump(train_data, f)
print(f"Saved backup full train pickle to {BACKUP_TRAIN_PKL_PATH}")

# --- Process test data ---
print("Processing test data...")
test_data = process_csv(TEST_CSV_PATH, TEST_IMG_DIR, CONCEPT_LABELS, CLASS_LABELS, is_train=False)
with open(BACKUP_TEST_PKL_PATH, 'wb') as f:
    pickle.dump(test_data, f)
print(f"Saved backup full test pickle to {BACKUP_TEST_PKL_PATH}\n")

def filter_existing(data, base_dir):
    filtered_data = []
    missing_files = []
    for item in data:
        img_path = os.path.join("/DATA/arnav", item['img_path'])
        if os.path.exists(img_path):
            filtered_data.append(item)
        else:
            missing_files.append(item['img_path'])
    return filtered_data, missing_files

train_data_clean, missing_train = filter_existing(train_data, TRAIN_IMAGE_DIR)
test_data_clean, missing_test = filter_existing(test_data, TEST_IMAGE_DIR)

print("Missing train images:", missing_train)
print("Missing test images:", missing_test)

# --- Save cleaned pickle files ---
with open(OUTPUT_TRAIN_PKL_PATH, 'wb') as f:
    pickle.dump(train_data_clean, f)
with open(OUTPUT_TEST_PKL_PATH, 'wb') as f:
    pickle.dump(test_data_clean, f)

print(f"\nSaved cleaned train pickle to {OUTPUT_TRAIN_PKL_PATH}")
print(f"Saved cleaned test pickle to {OUTPUT_TEST_PKL_PATH}")
print("\nData preprocessing complete with missing files filtered!")

# Inspection
print(f"\nInspection:\n")

train_pkl_path = "/DATA/arnav/vindxr/preprocessed/train.pkl"
with open(train_pkl_path, "rb") as f:
    train_data = pickle.load(f)

print(f"Loaded training data from: {train_pkl_path}")
print(f"Number of training instances: {len(train_data)}")
print("Sample training instance (first item):")
print(train_data[0])
print("-" * 50)  # Separator for clarity

test_pkl_path = "/DATA/arnav/vindxr/preprocessed/val.pkl"
with open(test_pkl_path, "rb") as f:
    test_data = pickle.load(f)

print(f"Loaded validation data from: {test_pkl_path}")
print(f"Number of validation instances: {len(test_data)}")
print("Sample validation instance (first item):")
print(test_data[0])
print("-" * 50)
