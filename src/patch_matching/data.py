"""
Dataset classes and data loading utilities for TinyImageNet-200 patch matching.
"""

import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from transformers import BeitFeatureExtractor

from patch_matching.config import Config


def get_matchnet_transforms() -> T.Compose:
    """Returns the transformation pipeline for MatchNet."""
    return T.Compose([
        T.Resize((Config.IMAGE_SIZE_MATCHNET, Config.IMAGE_SIZE_MATCHNET)),
        T.ToTensor(),
        T.Normalize(mean=[0.5] * 3, std=[0.5] * 3)
    ])


def get_beit_transforms(feature_extractor_name: str = Config.BEIT_BACKBONE) -> T.Compose:
    """Returns the transformation pipeline for BEiT."""
    feature_extractor = BeitFeatureExtractor.from_pretrained(feature_extractor_name)
    return T.Compose([
        T.Resize((Config.IMAGE_SIZE_BEIT, Config.IMAGE_SIZE_BEIT)),
        T.ToTensor(),
        T.Normalize(mean=feature_extractor.image_mean, std=feature_extractor.image_std),
    ])


class TinyImageNetDataset(Dataset):
    """Simple wrapper around the HuggingFace dataset for standard classification."""
    def __init__(self, hf_dataset, transform):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img = self.dataset[idx]["image"]
        label = self.dataset[idx]["label"]
        img = self.transform(img)
        return img, label


class ImagePairsDataset(Dataset):
    """
    Dataset for generating image pairs with binary labels (1=same, 0=different)
    for Siamese metric learning.
    """
    def __init__(self, hf_dataset, transform, mode="train"):
        self.dataset = hf_dataset
        self.transform = transform
        self.mode = mode
        self.label_to_indices = {}
        for i, ex in enumerate(hf_dataset):
            label = ex["label"]
            self.label_to_indices.setdefault(label, []).append(i)
        self.indices = list(range(len(hf_dataset)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        anchor = self.dataset[idx]
        anchor_img = self.transform(anchor["image"])
        anchor_label = anchor["label"]

        if self.mode == "test":
            # Deterministic pairing for testing
            pair_idx = (idx + 1) % len(self.dataset)
            pair = self.dataset[pair_idx]
            pair_img = self.transform(pair["image"])
            label = 1 if pair["label"] == anchor_label else 0
        else:
            # 50/50 chance for positive/negative pair during training
            if random.random() < 0.5:
                # Positive pair
                label = 1
                pos_idx = random.choice(self.label_to_indices[anchor_label])
                while pos_idx == idx and len(self.label_to_indices[anchor_label]) > 1:
                    pos_idx = random.choice(self.label_to_indices[anchor_label])
                pair_img = self.transform(self.dataset[pos_idx]["image"])
            else:
                # Negative pair
                label = 0
                neg_label = random.choice(
                    [l for l in self.label_to_indices if l != anchor_label]
                )
                neg_idx = random.choice(self.label_to_indices[neg_label])
                pair_img = self.transform(self.dataset[neg_idx]["image"])

        return anchor_img, pair_img, torch.tensor([label], dtype=torch.float32)


class PairsDataset(Dataset):
    """Generates a fixed set of entirely random pairs for testing."""
    def __init__(self, dataset, transform, num_pairs=50000):
        self.dataset = dataset
        self.transform = transform
        self.pairs = []
        self.labels = []
        
        num_samples = len(dataset)
        sampled_pairs = set()
        
        while len(sampled_pairs) < num_pairs:
            idx1, idx2 = random.sample(range(num_samples), 2)
            pair = tuple(sorted((idx1, idx2)))
            if pair not in sampled_pairs:
                sampled_pairs.add(pair)
                label1 = dataset[idx1]["label"]
                label2 = dataset[idx2]["label"]
                self.pairs.append(pair)
                self.labels.append(1 if label1 == label2 else 0)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        idx1, idx2 = self.pairs[idx]
        img1 = self.transform(self.dataset[idx1]["image"])
        img2 = self.transform(self.dataset[idx2]["image"])
        return img1, img2, self.labels[idx]


class BalancedPairsDataset(Dataset):
    """Generates a perfectly balanced fixed set of positive and negative pairs."""
    def __init__(self, dataset, transform, num_positive=25000, num_negative=25000):
        self.dataset = dataset
        self.transform = transform
        self.pairs = []
        self.labels = []
        
        label_to_indices = {}
        for i, item in enumerate(dataset):
            label = item["label"]
            label_to_indices.setdefault(label, []).append(i)
            
        positive_pairs = set()
        while len(positive_pairs) < num_positive:
            label = random.choice(list(label_to_indices.keys()))
            indices = label_to_indices[label]
            if len(indices) < 2: continue
            idx1, idx2 = random.sample(indices, 2)
            pair = tuple(sorted((idx1, idx2)))
            if pair not in positive_pairs:
                positive_pairs.add(pair)
                self.pairs.append(pair)
                self.labels.append(1)
                
        negative_pairs = set()
        labels_list = list(label_to_indices.keys())
        while len(negative_pairs) < num_negative:
            label1, label2 = random.sample(labels_list, 2)
            idx1 = random.choice(label_to_indices[label1])
            idx2 = random.choice(label_to_indices[label2])
            pair = tuple(sorted((idx1, idx2)))
            if pair not in positive_pairs and pair not in negative_pairs:
                negative_pairs.add(pair)
                self.pairs.append(pair)
                self.labels.append(0)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        idx1, idx2 = self.pairs[idx]
        img1 = self.transform(self.dataset[idx1]["image"])
        img2 = self.transform(self.dataset[idx2]["image"])
        return img1, img2, self.labels[idx]
