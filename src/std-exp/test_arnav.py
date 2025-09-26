# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.15.2
#   kernelspec:
#     display_name: cem
#     language: python
#     name: python3
# ---

# %load_ext autoreload
# %autoreload 2
import os
import sys
sys.path.append(os.path.abspath('ConceptBottleneck'))
sys.path.append(os.path.abspath('.'))

import torch
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
import torch.nn as nn
import torch.optim as optim
import pickle
import matplotlib.pyplot as plt
import torch.nn.functional as F
from PIL import Image
from captum.attr import visualization as viz
from matplotlib.colors import LinearSegmentedColormap
import cv2
from copy import copy 
import itertools
from matplotlib.patches import Circle
import json
import argparse
import logging 
import resource
import gc 
import secrets
from torch.utils.data import Subset

import warnings
warnings.filterwarnings('ignore')

from tqdm import tqdm

from ConceptBottleneck.CUB.dataset import load_data

from src.images import *
from src.util import *
from src.models import *
from src.plot import *

# ## Set up dataset + model

torch.cuda.set_per_process_memory_fraction(0.5)
resource.setrlimit(resource.RLIMIT_AS, (30 * 1024 * 1024 * 1024, -1))
torch.set_num_threads(1)

logging.basicConfig(level=logging.INFO)
logging.info("Setting up dataset")

# +
is_jupyter = 'ipykernel' in sys.modules
if is_jupyter:
    encoder_model='inceptionv3'
    seed = 44
    dataset_name = "CUB"
    train_variation = "none"
    model_type = "cem"
else:
    parser = argparse.ArgumentParser(description="Synthetic Dataset Experiments")

    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--train_variation', type=str, default='none', help='Which train variation to analyze')
    parser.add_argument('--model_type', type=str, default='joint', help='Which train variation to analyze')

    args = parser.parse_args()
    encoder_model = "inceptionv3" 
    seed = args.seed 
    dataset_name = "CUB"
    train_variation = args.train_variation
    model_type = args.model_type

parameters = {
    'dataset': dataset_name,
    'seed': seed, 
    'encoder_model': encoder_model ,
    'debugging': False,
    'epochs': 100,
    'lr': 0.005,
    'train_variation': train_variation,
    'model_type': model_type,
}

# -

train_loader, val_loader, test_loader, train_pkl, val_pkl, test_pkl = get_data(1,encoder_model=encoder_model,dataset_name=dataset_name)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

parameters

if model_type != 'joint':
    joint_model = get_synthetic_model(dataset_name,{'model_type': model_type, 'dataset': 'CUB', 'seed': seed})
else:
    joint_model = get_synthetic_model(dataset_name,parameters)
joint_model = joint_model.to(device)


run_model_function = run_joint_model
if model_type == "cem":
    run_model_function = run_cem_model
elif model_type == "probcbm":
    run_model_function = run_probcbm_model

# ## Plot the Dataset
# logging.info("Plotting Dataset")

# dataset_directory = "datasets"

# img_path = dataset_directory+'/'+train_pkl[0]['img_path']
# image = Image.open(img_path)
# plt.imshow(image)

# ## Accuracy

logging.info("Getting Accuracy")
train_acc =  get_accuracy(joint_model,run_model_function,train_loader, "CUB (Train)")
val_acc = get_accuracy(joint_model,run_model_function,val_loader, "CUB (Validation)")
test_acc = get_accuracy(joint_model,run_model_function,test_loader, "CUB (Test)")

if model_type == 'joint':
    concept_acc = get_concept_accuracy_by_concept(joint_model,run_model_function,test_loader, "CUB (Test, Concept Accuracy)")
    locality_intervention = float(1 - torch.mean(concept_acc).detach().numpy())
    json.dump({'locality_intervention': locality_intervention},open("results/CUB/locality_intervention.json","w"))

torch.cuda.empty_cache()

# ## Using Part Annotations

logging.info("Using Part Annotations")

# +
part_location_path = dataset_directory + "/CUB/metadata/parts/part_locs.txt"
part_list_path = dataset_directory + "/CUB/metadata/parts/parts.txt"

part_file = open(part_location_path).read().strip().split("\n")
part_list = open(part_list_path).read().strip().split("\n")
part_list = [' '.join(i.split(' ')[1:]) for i in part_list]

# Read attribute names
attribute_path = dataset_directory + "/CUB/metadata/attributes.txt"
attribute_names = open(attribute_path).read().strip().split("\n")
attribute_names = [' '.join(i.split(' ')[1:]) for i in attribute_names]

# Print shapes and samples
print("Total entries in part_locs.txt (part_file):", len(part_file))
print("Sample part_file line:", part_file[0])

print("Total entries in parts.txt (part_list):", len(part_list))
print("Sample part_list entry:", part_list[0])

print("Total attribute names:", len(attribute_names))
print("Sample attribute name:", attribute_names[0])

# Optionally print a few more examples if needed
print("\nFirst 5 part_list entries:")
for part in part_list[:5]:
    print("-", part)

print("\nFirst 5 attribute names:")
for attr in attribute_names[:5]:
    print("-", attr)

# +
parts_to_attribute = {}

print("Building parts_to_attribute mapping...\n")

for i in tqdm(range(len(part_list)), desc="Mapping parts to attributes"):
    # Group left/right symmetric parts together
    if 'left' in part_list[i] or 'right' in part_list[i]:
        opposite = part_list[i].replace('left','RIGHT').replace('right','LEFT').lower()
        indices = sorted([i, part_list.index(opposite)])
        current_name = '^'.join([str(j) for j in indices])
    else:
        current_name = str(i)

    parts_to_attribute[current_name] = [] 
    parts_split = part_list[i].split(' ')

    for j in range(len(attribute_names)):
        main_part = set(attribute_names[j].split("::")[0].split("_"))

        if len(main_part.intersection(parts_split)) > 0:
            parts_to_attribute[current_name].append(j)

    # Print current mapping
    print(f"Part {i}: '{part_list[i]}' --> Key: {current_name}, Matches: {len(parts_to_attribute[current_name])}")

# Summary
print("\nTotal unique part keys (after left/right merge):", len(parts_to_attribute))

# Show first 5 entries in the mapping
print("\nSample parts_to_attribute mapping:")
sample_keys = list(parts_to_attribute.keys())[:5]
for key in sample_keys:
    attr_indices = parts_to_attribute[key]
    attr_names = [attribute_names[idx] for idx in attr_indices]
    print(f"  Key: {key} -> {len(attr_indices)} attributes")
    for name in attr_names[:3]:  # show only first 3 attributes for brevity
        print("    -", name)
    if len(attr_names) > 3:
        print("    ...")
# -

locations_by_image_id = {}
count_visible_parts = 0

for i in tqdm(part_file, desc="Processing part locations"):
    split_vals = i.split(' ')

    if split_vals[-1] == '1':  # visible flag
        image_id = int(split_vals[0])
        part_id = int(split_vals[1]) - 1  # 0-indexed
        x = float(split_vals[2])
        y = float(split_vals[3])

        if image_id not in locations_by_image_id:
            locations_by_image_id[image_id] = {}

        locations_by_image_id[image_id][part_id] = (x, y)
        count_visible_parts += 1

print("Total images with part locations:", len(locations_by_image_id))
print("Total visible parts processed:", count_visible_parts)

# Print sample info for first 3 images
sample_images = list(locations_by_image_id.keys())[:3]
for img_id in sample_images:
    parts = locations_by_image_id[img_id]
    print(f"\nImage ID: {img_id}, Number of visible parts: {len(parts)}")
    for pid, coords in list(parts.items())[:5]:  # show up to first 5 parts
        print(f"  Part ID {pid}: Location {coords}")

# #### Impact of Masking on Predictions

logging.info("Impact of Epsilon")

with torch.no_grad():
    initial_predictions = [] 
    for data_point in tqdm(test_loader, desc=f"Epsilon Impact", leave=False):
        x,y,c = data_point 
        _, initial_predictions_batch = run_model_function(joint_model,x.to(device))
        initial_predictions_batch = torch.nn.Sigmoid()(initial_predictions_batch.detach().cpu().T)
        initial_predictions.append(initial_predictions_batch.numpy())
    initial_predictions = np.row_stack(initial_predictions)
    

torch.cuda.empty_cache()

valid_parts = [int(i) for i in parts_to_attribute if '^' not in i and parts_to_attribute[i] != []]
print(f"Total valid parts (no ^ and with attributes): {len(valid_parts)}")

results_by_part_mask = {}

epsilon = 0.3
test_data_num = 100

main_part = valid_parts[0]
mask_part = valid_parts[0]
results_by_part_mask[part_list[main_part]] = {}

main_attributes = parts_to_attribute[str(main_part)]
mask_attributes = parts_to_attribute[str(mask_part)]

print(f"Main part index: {main_part}, name: {part_list[main_part]}")
print(f"Number of main attributes: {len(main_attributes)}")
print(f"Mask part index: {mask_part}, name: {part_list[mask_part]}")
print(f"Number of mask attributes: {len(mask_attributes)}")

# Clear memory and load data
gc.collect()
test_images, test_y, test_c = unroll_data(test_loader)

print(f"Loaded test_images shape: {test_images.shape if test_images is not None else None}")
print(f"Loaded test_y shape: {test_y.shape if test_y is not None else None}")
print(f"Loaded test_c shape: {test_c.shape if test_c is not None else None}")

valid_data_points = [i for i in range(len(test_pkl))
                     if main_part in locations_by_image_id[test_pkl[i]['id']] 
                     and mask_part in locations_by_image_id[test_pkl[i]['id']]]

print(f"Number of valid data points with both main and mask parts visible: {len(valid_data_points)}")

data_points = random.sample(valid_data_points, test_data_num)
print(f"Randomly sampled {len(data_points)} data points for testing.")

# Using tqdm for progress tracking in list comprehension is tricky,
# so convert to a for loop with tqdm instead:
other_part_locations = []
print("\nGetting other part locations for sampled data points...")
for data_point in tqdm(data_points, desc="Processing data points"):
    locations_for_point = []
    for new_part in valid_parts:
        if new_part != mask_part and new_part in locations_by_image_id[test_pkl[data_point]['id']]:
            loc = get_part_location(data_point, new_part, locations_by_image_id, test_pkl)
            locations_for_point.append(loc)
    other_part_locations.append(locations_for_point)

# Print some sample outputs for the first 3 data points
print("\nSample other_part_locations (first 3 data points):")
for idx, locs in enumerate(other_part_locations[:3]):
    print(f" Data point {idx} has {len(locs)} locations")
    print(f"  Locations: {locs[:5]}")  # print up to 5 locations per data point

# -

gc.collect()

data_points = [1,2,3]

subset_loader = torch.utils.data.DataLoader(
    Subset(test_loader.dataset, data_points),
    batch_size=len(data_points),  # Load all at once for efficiency
    shuffle=False,
    num_workers=test_loader.num_workers,
    pin_memory=test_loader.pin_memory
)


for main_part in tqdm(valid_parts, desc="Main Part Loop"):
    results_by_part_mask[part_list[main_part]] = {}

    for mask_part in tqdm(valid_parts, desc=f"Masking for {part_list[main_part]}", leave=False):
        main_attributes = parts_to_attribute[str(main_part)]
        mask_attributes = parts_to_attribute[str(mask_part)]
        test_images, test_y, test_c = None, None, None 
        gc.collect() 
        valid_data_points = [i for i in range(len(test_pkl)) if main_part in locations_by_image_id[test_pkl[i]['id']] and mask_part in locations_by_image_id[test_pkl[i]['id']]]
        data_points = random.sample(valid_data_points,test_data_num)
        other_part_locations = [[get_part_location(data_point,new_part, locations_by_image_id, test_pkl) for new_part in valid_parts if new_part!=mask_part and new_part in locations_by_image_id[
            test_pkl[data_point]['id']]] for data_point in data_points]
        
        subset_loader = torch.utils.data.DataLoader(
            Subset(test_loader.dataset, data_points),
            batch_size=len(data_points),  # Load all at once for efficiency
            shuffle=False,
            num_workers=test_loader.num_workers,
            pin_memory=test_loader.pin_memory
        )

        test_images, test_y, test_c = unroll_data(subset_loader)
        
        masked_dataset = [mask_image_closest(
                    test_images[i],
                    get_part_location(data_points[i], mask_part, locations_by_image_id, test_pkl),
                    other_part_locations[i],
                    epsilon=epsilon,
                    color=torch.mean(test_images, dim=(0,2,3)).numpy().astype(np.float64)*2+0.5
                    ) for i in tqdm(range(len(data_points)), desc="Masking Images", leave=False)]
        
        masked_dataset = torch.stack(masked_dataset)    

        final_predictions = None 
        with torch.no_grad():
            _, final_predictions_batch = run_model_function(joint_model,masked_dataset.to(device))
            final_predictions_batch = torch.nn.Sigmoid()(final_predictions_batch.detach().cpu().T)
            final_predictions = final_predictions_batch.numpy()

        print("Initial predictions shape:", initial_predictions.shape)
        print("Final predictions shape:", final_predictions.shape)
        print("Main attribute max index:", np.max(main_attributes))

        avg_diff = np.mean(np.abs(initial_predictions[data_points] - final_predictions)[:,main_attributes])
        std_diff = np.std(np.abs(initial_predictions[data_points] - final_predictions)[:,main_attributes])

        results_by_part_mask[part_list[main_part]][part_list[mask_part]] = (avg_diff,std_diff)


results = {
    'part_mask': results_by_part_mask, 
    'parameters': {
        'seed': seed, 
        'epsilon': epsilon, 
        'parts': part_list, 
        'images_per_mask': test_data_num, 
        'dataset': 'CUB', 
        'train_variation': train_variation, 
    }, 
    'train_acc': train_acc,
    'val_acc': val_acc,
    'test_acc': test_acc, 
}

for i in results['part_mask']:
    for j in results['part_mask'][i]:
        results['part_mask'][i][j] = (float(results['part_mask'][i][j][0]),float(results['part_mask'][i][j][1]))

# +
# save_name = "mask_epsilon_{}.json".format(seed)
# if train_variation != 'none':
#     save_name = "mask_epsilon_{}_{}.json".format(train_variation,seed)

if model_type == 'joint' and train_variation == 'none':
    save_name = "mask_epsilon_mean_color_{}.json".format(seed)
elif model_type != 'joint':
    save_name = "mask_epsilon_mean_color_{}_{}.json".format(seed,model_type)
# -

json.dump(results,open("results/cub/{}".format(save_name),"w"))