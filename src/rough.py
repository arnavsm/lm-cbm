import pickle

pkl_path = "/DATA/arnav/vindxr/preprocessed/val.pkl"
with open(pkl_path, "rb") as f:
    data = pickle.load(f)

print("Number of instances in test:", len(data))

train_pkl_path = "/DATA/arnav/vindxr/preprocessed/train.pkl"
with open(train_pkl_path, "rb") as f:
    train_data = pickle.load(f)

print("Number of instances in train:", len(train_data))
# Path to your .pkl file
# pkl_path = '/home/arnav/work/med-cbm/datasets/coco/preprocessed/train.pkl'

# with open(pkl_path, 'rb') as f:
#     data = pickle.load(f)
# print(data[0])

# chest_pkl_path = '/DATA/arnav/vindxr/preprocessed/vindr_train_data.pkl'

# with open(chest_pkl_path, 'rb') as f:
#     data = pickle.load(f)
# print(data[0])


# for nw in [0, 2, 4, 8, 16]:
#     start = time.time()
#     loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=nw, pin_memory=True)
#     for i, (x, y, a) in enumerate(loader):
#         if i == 100:  # only time 100 batches
#             break
#     print(f"num_workers={nw} -> {time.time()-start:.2f} sec for 100 batches")