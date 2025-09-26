import pickle

import numpy as np

# Path to your .pkl file
pkl_path = 'datasets/CUB/preprocessed/train.pkl'

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

print(f"Total entries in dataset: {len(data)}")

# Example: Print info for first 3 entries
for i, entry in enumerate(data[:3]):
    print(f"\n--- Entry {i+1} ---")
    print(f"ID: {entry['id']}")
    print(f"Image Path: {entry['img_path']}")
    print(f"Class Label: {entry['class_label']}")
    
    # Convert np.int64 attributes to int
    attributes = list(map(int, entry['attribute_label']))
    certainty = list(map(int, entry['attribute_certainty']))
    
    print(f"Attribute Label (length {len(attributes)}): {attributes[:10]}...")
    print(f"Attribute Certainty (length {len(certainty)}): {certainty[:10]}...")