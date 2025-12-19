# med-cbm/src/med-exp/vindxr/vindxr_analysis.py

import sys
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pickle
import json
import random
import logging
import numpy as np
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Subset

# Add project paths
sys.path.append(os.path.abspath('ConceptBottleneck'))
sys.path.append(os.path.abspath('.'))

from src.util import *
from src.models import *

import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# Configuration
# -------------------------------
torch.cuda.set_per_process_memory_fraction(0.5)
torch.set_num_threads(1)
logging.basicConfig(level=logging.INFO)

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--model_type",
    type=str,
    default="joint",
    choices=["joint", "independent", "sequential"]
)
parser.add_argument("--encoder_model", type=str, default="inceptionv3")
parser.add_argument("--train_variation", type=str, default="none")

args = parser.parse_args()

seed = args.seed
model_type = args.model_type
encoder_model = args.encoder_model
train_variation = args.train_variation

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"{device}")

# -------------------------------
# Concept Labels (VindrX)
# -------------------------------
CONCEPT_LABELS = [
    'Aortic enlargement', 'Atelectasis', 'Calcification', 'Cardiomegaly',
    'Clavicle fracture', 'Consolidation', 'Edema', 'Emphysema',
    'Enlarged PA', 'ILD', 'Infiltration', 'Lung Opacity',
    'Lung cavity', 'Lung cyst', 'Mediastinal shift', 'Nodule/Mass',
    'Pleural effusion', 'Pleural thickening', 'Pneumothorax',
    'Pulmonary fibrosis', 'Rib fracture', 'Other lesion'
]

concepts = list(range(len(CONCEPT_LABELS)))  # concept IDs
relevant_concepts = CONCEPT_LABELS

# -------------------------------
# Load Data
# -------------------------------  # your CBM load_data function
dataset_directory = "/DATA/arnav"

logging.info("Loading VindrX data...")

train_pkl = pickle.load(open("/DATA/arnav/vindxr/preprocessed/train.pkl","rb"))
val_pkl   = pickle.load(open("/DATA/arnav/vindxr/preprocessed/val.pkl","rb"))
test_pkl  = pickle.load(open("/DATA/arnav/vindxr/preprocessed/val.pkl","rb"))  # if no separate test.pkl
train_loader, val_loader, test_loader = get_data_vindxr(train_pkl=train_pkl, val_pkl=val_pkl, encoder_model=encoder_model)

# -------------------------------
# Load Bounding Boxes
# -------------------------------
logging.info("Loading bounding boxes...")
bboxes = pickle.load(open("/DATA/arnav/vindxr/preprocessed/bboxes.pkl","rb"))

locations_by_image = {}
for img_id, concept_bbox_dict in bboxes.items():
    locations_by_image[img_id] = [[] for _ in range(len(CONCEPT_LABELS))]
    for i, concept_name in enumerate(CONCEPT_LABELS):
        if concept_name in concept_bbox_dict:
            locations_by_image[img_id][i] = concept_bbox_dict[concept_name]

# -------------------------------
# Load / Initialize Model
# -------------------------------
logging.info("Initializing model...")
if model_type != 'joint':
    v_model = get_synthetic_model("vindxr", {'model_type': model_type, 'dataset': 'vindxr', 'seed': seed})
else:
    parameters = {
        'dataset': 'vindxr',
        'seed': seed,
        'encoder_model': encoder_model,
        'debugging': False,
        'epochs': 25,
        'lr': 0.01,
        'train_variation': train_variation,
        'model_type': model_type,
    }
    v_model = get_synthetic_model("vindxr", parameters)

if model_type == "joint":
    run_model_function = run_joint_model
    v_model = v_model.to(device)
# elif model_type == "cem":
#     run_model_function = run_cem_model
# elif model_type == "probcbm":
#     run_model_function = run_probcbm_model
elif model_type == "independent":
    run_model_function = run_independent_model
    v_model = [v_model[0].to(device), v_model[1].to(device)]
elif model_type == "sequential":
    run_model_function = run_sequential_model
    v_model = [v_model[0].to(device), v_model[1].to(device)]
else:
    raise ValueError(f"Unknown model_type {model_type}")

# -------------------------------
# Dataset Inspection Example
# -------------------------------
# img_path = train_pkl[0]['img_path']
# image = Image.open("/DATA/arnav/" + img_path)
# plt.imshow(image)
# plt.title([relevant_concepts[i] for i,val in enumerate(train_pkl[0]['attribute_label']) if val==1])
# plt.show()

# -------------------------------
# Accuracy
# -------------------------------
logging.info("Evaluating accuracy...")
train_acc = get_accuracy(v_model, run_model_function, train_loader, "VindrX (Train)")
val_acc   = get_accuracy(v_model, run_model_function, val_loader, "VindrX (Validation)")
# test_acc  = get_accuracy(v_model, run_model_function, test_loader, "VindrX (Test)")

print("Train Accuracy:", train_acc)
print("Val Accuracy:", val_acc)
# print("Test Accuracy:", test_acc)

# if model_type != 'joint':
concept_acc = get_concept_accuracy_by_concept(v_model, run_model_function, test_loader, "VindrX (Test, Concept Accuracy)")
locality_intervention = float(1 - torch.mean(concept_acc).detach().numpy())
json.dump({'locality_intervention': locality_intervention}, open(f"results/vindxr/locality_intervention_{model_type}_{seed}.json", "w"))

torch.cuda.empty_cache()

# -------------------------------
# Part Annotation Impact
# -------------------------------
logging.info("Evaluating impact of masking concepts...")
initial_predictions = []

with torch.no_grad():
    for data_point in tqdm(test_loader, desc="Initial Predictions"):
        x, y, c = data_point
        _, initial_pred_batch = run_model_function(v_model, x.to(device))
        initial_pred_batch = torch.sigmoid(initial_pred_batch.detach().cpu().T)
        initial_predictions.append(initial_pred_batch.numpy())
    initial_predictions = np.row_stack(initial_predictions)

results_by_part_mask = {}
test_data_num = 10 # Change by Seeing How Many Valid Pairs How Many Total
valid_pairs = [(i,j) for i in range(len(concepts)) for j in range(len(concepts))
               if len([k for k in range(len(test_pkl)) if test_pkl[k]['attribute_label'][i] == 1 and test_pkl[k]['attribute_label'][j] == 1]) > test_data_num]
print(valid_pairs)

for main_part, mask_part in tqdm(valid_pairs, desc="Main Part Loop"):
    if relevant_concepts[main_part] not in results_by_part_mask:
        results_by_part_mask[relevant_concepts[main_part]] = {}

    valid_data_points = [k for k in range(len(test_pkl))
                         if test_pkl[k]['attribute_label'][main_part] == 1 and test_pkl[k]['attribute_label'][mask_part] == 1]
    # valid_data_points = [k for k in range(len(test_pkl)) if test_pkl[k]['attribute_label'][main_part] == 1]
    
    data_points = random.sample(valid_data_points, test_data_num)

    subset_loader = torch.utils.data.DataLoader(
        Subset(test_loader.dataset, data_points),
        batch_size=len(data_points),
        shuffle=False
    )

    test_images, test_y, _ = unroll_data(subset_loader)
    masked_dataset = [mask_bbox(test_images[i],
                                [get_new_x_y_vindxr(locations_by_image[test_pkl[idx]['id']][mask_part][k], idx, test_pkl, dataset_directory=dataset_directory)
                                 for k in range(len(locations_by_image[test_pkl[idx]['id']][mask_part]))])
                      for i, idx in enumerate(data_points)]
    masked_dataset = torch.stack(masked_dataset)

    with torch.no_grad():
        _, final_pred_batch = run_model_function(v_model, masked_dataset.to(device))
        final_pred_batch = torch.sigmoid(final_pred_batch.detach().cpu().T)
        final_predictions = final_pred_batch.numpy()

    avg_diff = np.mean(np.abs(initial_predictions[data_points] - final_predictions)[:, main_part])
    std_diff = np.std(np.abs(initial_predictions[data_points] - final_predictions)[:, main_part])

    results_by_part_mask[relevant_concepts[main_part]][relevant_concepts[mask_part]] = (float(avg_diff), float(std_diff))

# -------------------------------
# Save Results
# -------------------------------
results = {
    'part_mask': results_by_part_mask,
    'parameters': {
        'seed': seed,
        'concepts': relevant_concepts,
        'images_per_mask': test_data_num,
        'dataset': 'vindxr',
        'train_variation': train_variation,
        'model_type': model_type,
    },
    'train_acc': train_acc,
    'val_acc': val_acc,
    # 'test_acc': test_acc,
}

os.makedirs("results/vindxr", exist_ok=True)
json.dump(results, open(f"results/vindxr/mask_{model_type}_{train_variation}_{seed}.json", "w"))
print("VindrX experiment completed and results saved!")