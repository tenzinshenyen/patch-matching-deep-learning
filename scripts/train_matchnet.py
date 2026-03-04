import os
import torch
from torch.utils.data import DataLoader

from patch_matching.config import Config
from patch_matching.data import ImagePairsDataset, get_matchnet_transforms
from patch_matching.models import MatchNet
from patch_matching.train import train_epoch_metrics, validate_metrics

from datasets import load_dataset


def main():
    print("Loading Tiny ImageNet dataset...")
    train_dataset = load_dataset(Config.DATASET_ID, split="train")
    val_dataset = load_dataset(Config.DATASET_ID, split="validation")

    print("Configuring DataLoaders...")
    transform = get_matchnet_transforms()
    train_loader = DataLoader(
        ImagePairsDataset(train_dataset, transform, "train"), 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True
    )
    val_loader = DataLoader(
        ImagePairsDataset(val_dataset, transform, "val"), 
        batch_size=Config.BATCH_SIZE
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MatchNet on: {device}")
    
    model = MatchNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.DEFAULT_LEARNING_RATE_MATCHNET)
    criterion = torch.nn.BCELoss()

    os.makedirs(Config.MODEL_SAVE_DIR, exist_ok=True)
    
    print("\nStarting Training...")
    best_val_acc = 0.0

    for epoch in range(Config.EPOCHS):
        train_loss, train_acc = train_epoch_metrics(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate_metrics(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{Config.EPOCHS}: "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} "
              f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
             best_val_acc = val_acc
             save_path = os.path.join(Config.MODEL_SAVE_DIR, "matchnet_best.pth")
             torch.save(model.state_dict(), save_path)
             print(f"--> Saved best model to {save_path}")
             
    print("Training Complete!")


if __name__ == "__main__":
    main()
