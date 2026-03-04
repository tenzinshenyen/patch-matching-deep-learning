import os
import torch

from patch_matching.config import Config
from patch_matching.data import get_matchnet_transforms, get_beit_transforms
from patch_matching.models import MatchNet
from patch_matching.evaluate import compute_test_embeddings, evaluate_similarity_from_embeddings

from transformers import BeitForImageClassification
from datasets import load_dataset


def evaluate_matchnet(device):
    print("Evaluating MatchNet Similarity...")
    model_path = os.path.join(Config.MODEL_SAVE_DIR, "matchnet_best.pth")
    if not os.path.exists(model_path):
        print(f"Error: Could not find model at {model_path}. Please train MatchNet first.")
        return

    model = MatchNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    test_dataset = load_dataset(Config.DATASET_ID, split="test")
    transform = get_matchnet_transforms()
    
    embeddings, labels = compute_test_embeddings(model, test_dataset, transform, device)
    evaluate_similarity_from_embeddings(embeddings, labels, threshold=0.96)


def evaluate_beit(device):
    print("Evaluating BEiT Similarity...")
    model_path = os.path.join(Config.MODEL_SAVE_DIR, "beit_best.pth")
    if not os.path.exists(model_path):
        print(f"Error: Could not find model at {model_path}. Please train BEiT first.")
        return

    model = BeitForImageClassification.from_pretrained(
        Config.BEIT_BACKBONE, 
        num_labels=Config.NUM_CLASSES, 
        ignore_mismatched_sizes=True
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    test_dataset = load_dataset(Config.DATASET_ID, split="test")
    transform = get_beit_transforms()
    
    embeddings, labels = compute_test_embeddings(model, test_dataset, transform, device, is_beit=True)
    evaluate_similarity_from_embeddings(embeddings, labels, threshold=0.9992)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation on: {device}")
    
    print("\n--- MatchNet ---")
    evaluate_matchnet(device)
    
    print("\n--- BEiT ---")
    evaluate_beit(device)


if __name__ == "__main__":
    main()
