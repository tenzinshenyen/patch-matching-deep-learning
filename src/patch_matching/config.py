"""
Configuration constants and settings for the patch-matching deep learning models.
"""

from dataclasses import dataclass

@dataclass
class Config:
    # Dataset configurations
    DATASET_ID: str = "slegroux/tiny-imagenet-200-clean"
    IMAGE_SIZE_MATCHNET: int = 64
    IMAGE_SIZE_BEIT: int = 224
    
    # Model configurations
    BEIT_BACKBONE: str = "microsoft/beit-base-patch16-224"
    NUM_CLASSES: int = 200 # For Tiny-Imagenet
    
    # Training defaults
    DEFAULT_LEARNING_RATE_MATCHNET: float = 1e-4
    DEFAULT_LEARNING_RATE_BEIT: float = 5e-4
    BATCH_SIZE: int = 32
    EPOCHS: int = 5
    SIMILARITY_THRESHOLD: float = 0.5
    EMBEDDING_SIMILARITY_THRESHOLD: float = 0.96 # Cosine similarity threshold

    # Paths
    MODEL_SAVE_DIR: str = "models/"
