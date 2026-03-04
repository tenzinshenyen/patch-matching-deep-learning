"""
Deep learning model architectures for patch and image similarity.
"""

import torch
import torch.nn as nn
from transformers import BeitModel


class MatchNet(nn.Module):
    """
    MatchNet implementation consisting of a shared convolutional feature extractor
    and a fully-connected metric network.
    """
    def __init__(self):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=7, stride=1, padding=3),  # Conv0
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),  # Pool0
            
            nn.Conv2d(24, 64, kernel_size=5, padding=2),  # Conv1
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),  # Pool1
            
            nn.Conv2d(64, 96, kernel_size=3, padding=1),  # Conv2
            nn.ReLU(),
            nn.Conv2d(96, 96, kernel_size=3, padding=1),  # Conv3
            nn.ReLU(),
            nn.Conv2d(96, 64, kernel_size=3, padding=1),  # Conv4
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),  # Pool4
        )
        self.bottleneck = nn.Linear(8 * 8 * 64, 128)
        self.metric_network = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def extract_features(self, x):
        """Extracts the flattened bottleneck features for an image."""
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)
        return self.bottleneck(x)

    def forward(self, x1, x2):
        """Passes two images through the Siamese network to compute a similarity score."""
        f1 = self.extract_features(x1)
        f2 = self.extract_features(x2)
        pair = torch.cat([f1, f2], dim=1)
        return self.metric_network(pair)


class BEiTSimilarityModel(nn.Module):
    """
    Siamese network utilizing a pretrained BEiT model backbone
    connected to a binary similarity classification head.
    """
    def __init__(self, backbone: BeitModel, embed_dim: int = 768):
        super().__init__()
        self.backbone = backbone
        self.backbone.eval()  # Freeze BEiT
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Similarity head — takes 2 embeddings and outputs a similarity score
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 256), 
            nn.ReLU(), 
            nn.Linear(256, 1), 
            nn.Sigmoid()
        )

    def forward(self, img1, img2):
        """Extracts class token embeddings and predicts similarity score."""
        with torch.no_grad():
            emb1 = self.backbone(pixel_values=img1).last_hidden_state[:, 0]
            emb2 = self.backbone(pixel_values=img2).last_hidden_state[:, 0]
        x = torch.cat([emb1, emb2], dim=1)
        return self.classifier(x)
