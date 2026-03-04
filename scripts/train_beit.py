import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from patch_matching.config import Config
from patch_matching.data import TinyImageNetDataset, get_beit_transforms
from patch_matching.train import train_epoch_classification, validate_classification
from transformers import BeitForImageClassification
from datasets import load_dataset


def main():
    print("Loading Tiny ImageNet dataset...")
    train_dataset = load_dataset(Config.DATASET_ID, split="train")
    val_dataset = load_dataset(Config.DATASET_ID, split="validation")

    print("Configuring DataLoaders...")
    transform = get_beit_transforms()
    
    # Needs a smaller batch size usually due to size of BEiT
    batch_size = 64
    
    train_loader = DataLoader(
        TinyImageNetDataset(train_dataset, transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        TinyImageNetDataset(val_dataset, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training BEiT on: {device}")

    # Load BEiT model for 200 class tiny-imagenet
    model = BeitForImageClassification.from_pretrained(
        Config.BEIT_BACKBONE, 
        num_labels=Config.NUM_CLASSES, 
        ignore_mismatched_sizes=True
    ).to(device)

    # Freeze everything except classifier
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=Config.DEFAULT_LEARNING_RATE_BEIT, 
        weight_decay=0.01
    )
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    scaler = torch.cuda.amp.GradScaler()  # For Mixed Precision

    os.makedirs(Config.MODEL_SAVE_DIR, exist_ok=True)
    
    print("\nStarting Training...")
    best_val_acc = 0.0

    for epoch in range(Config.EPOCHS):
        train_loss, train_acc = train_epoch_classification(model, train_loader, optimizer, criterion, scaler, device)
        val_loss, val_acc = validate_classification(model, val_loader, criterion, device)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{Config.EPOCHS}: "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} "
              f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
             best_val_acc = val_acc
             save_path = os.path.join(Config.MODEL_SAVE_DIR, "beit_best.pth")
             torch.save(model.state_dict(), save_path)
             print(f"--> Saved best model to {save_path}")
             
    print("Training Complete!")


if __name__ == "__main__":
    main()
