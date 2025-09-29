"""
Vindr-CXR Dataset and DataLoader utilities
"""

import os
import torch
import pickle
import numpy as np
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, BatchSampler

import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut


class VinDxrDataset(Dataset):
    """
    Torch Dataset for Vindr-CXR, CUB-style but adapted for DICOM X-rays
    """

    def __init__(self, pkl_file_paths, use_attr=True, no_img=False, uncertain_label=False,
                 image_dir=None, n_class_attr=2, experiment_name='', transform=None,
                 path_transform=lambda path: path, concept_restriction=None):
        """
        Arguments:
            pkl_file_paths: list of pickle files containing dictionaries with:
                            'img_path', 'attribute_label', 'uncertain_attribute_label', 'class_label'
            use_attr: whether to return attributes
            no_img: whether to skip loading images (return only labels)
            uncertain_label: if True, use 'uncertain_attribute_label' (max certainty)
            image_dir: optional base directory for images
            n_class_attr: number of classes per attribute (2 for binary)
            transform: torchvision transform to apply to images
            path_transform: function to modify img_path if needed
            concept_restriction: list of allowed concept binary patterns (optional)
        """
        self.data = []
        for file_path in pkl_file_paths:
            self.data.extend(pickle.load(open(file_path, 'rb')))

        self.transform = transform
        self.use_attr = use_attr
        self.no_img = no_img
        self.uncertain_label = uncertain_label
        self.image_dir = image_dir
        self.n_class_attr = n_class_attr
        self.path_transform = path_transform
        self.experiment_name = experiment_name

        # Concept restriction filter
        if concept_restriction:
            num_attributes = len(self.data[0]['attribute_label'])
            concepts_to_binary = []
            for n in concept_restriction:
                binary_str = bin(n)[2:]  # Remove '0b'
                binary_list = [0]*(num_attributes - len(binary_str)) + [int(b) for b in binary_str]
                concepts_to_binary.append(binary_list)
            self.data = [i for i in self.data if i['attribute_label'] in concepts_to_binary]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_data = self.data[idx]
        img_path = self.path_transform(img_data['img_path'])

        # Load DICOM image and convert to RGB
        if not self.no_img:
            ds = pydicom.dcmread(img_path)
            array = apply_voi_lut(ds.pixel_array, ds)
            if ds.PhotometricInterpretation == "MONOCHROME1":
                array = array.max() - array
            array = array - array.min()
            array = array / array.max()
            array = (array * 255.0).astype(np.uint8)
            img = Image.fromarray(array).convert('RGB')
            if self.transform:
                img = self.transform(img)
        else:
            img = None

        # Select attribute labels
        if self.use_attr:
            if self.uncertain_label:
                attr_label = img_data.get('uncertain_attribute_label', img_data['attribute_label'])
            else:
                attr_label = img_data['attribute_label']
        else:
            attr_label = None

        class_label = img_data['class_label']

        # Return combinations depending on flags
        if self.no_img:
            if self.n_class_attr == 3 and self.use_attr:
                one_hot_attr_label = np.zeros((len(attr_label), self.n_class_attr))
                one_hot_attr_label[np.arange(len(attr_label)), attr_label] = 1
                return one_hot_attr_label, class_label
            else:
                return attr_label, class_label
        else:
            if self.use_attr:
                return img, class_label, attr_label
            else:
                return img, class_label


class ImbalancedDatasetSampler(torch.utils.data.sampler.Sampler):
    """
    Samples elements randomly from a dataset to handle imbalanced attributes
    """

    def __init__(self, dataset, indices=None):
        self.indices = list(range(len(dataset))) if indices is None else indices
        self.num_samples = len(self.indices)

        # compute label distribution for first attribute
        label_to_count = {}
        for idx in self.indices:
            label = dataset.data[idx]['attribute_label'][0]
            label_to_count[label] = label_to_count.get(label, 0) + 1

        self.weights = torch.DoubleTensor([1.0 / label_to_count[dataset.data[idx]['attribute_label'][0]]
                                           for idx in self.indices])

    def __iter__(self):
        return (self.indices[i] for i in torch.multinomial(self.weights, self.num_samples, replacement=True))

    def __len__(self):
        return self.num_samples


def load_data(pkl_paths, use_attr=True, no_img=False, batch_size=32, uncertain_label=False,
              n_class_attr=2, image_dir=None, resampling=False, resol=299, path_transform=None,
              experiment_name='', get_raw=False, is_training=True, resize=True, one_batch=False,
              concept_restriction=None, get_label_free=False, num_workers=1):
    """
    Returns a PyTorch DataLoader for VinDxrDataset
    """
    if path_transform is None:
        path_transform = lambda path: path

    # Set up transforms
    if get_raw:
        transform = transforms.Compose([transforms.CenterCrop(resol), transforms.ToTensor()])
    else:
        transform_list = [transforms.Resize((resol, resol)), transforms.ToTensor()]
        if not get_label_free:
            transform_list.append(transforms.Normalize(mean=[0.5]*3, std=[2]*3))
        transform = transforms.Compose(transform_list)

    dataset = VinDxrDataset(pkl_paths, use_attr, no_img, uncertain_label, image_dir,
                             n_class_attr, experiment_name, transform, path_transform,
                             concept_restriction)

    shuffle = is_training and not one_batch
    drop_last = is_training

    if resampling:
        sampler = BatchSampler(ImbalancedDatasetSampler(dataset), batch_size=batch_size, drop_last=drop_last)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)

    return loader


def find_class_imbalance(pkl_file, multiple_attr=False, attr_idx=-1):
    """
    Compute class imbalance ratio for binary attributes
    """
    imbalance_ratio = []
    data = pickle.load(open(pkl_file, 'rb'))
    n = len(data)
    n_attr = len(data[0]['attribute_label'])
    if attr_idx >= 0:
        n_attr = 1

    if multiple_attr:
        n_ones = [0] * n_attr
        total = [n] * n_attr
    else:
        n_ones = [0]
        total = [n * n_attr]

    for d in data:
        labels = d['attribute_label']
        if multiple_attr:
            for i in range(n_attr):
                n_ones[i] += labels[i]
        else:
            if attr_idx >= 0:
                n_ones[0] += labels[attr_idx]
            else:
                n_ones[0] += sum(labels)

    for j in range(len(n_ones)):
        imbalance_ratio.append(total[j]/n_ones[j] - 1)

    if not multiple_attr:
        imbalance_ratio *= n_attr

    return imbalance_ratio