"""
Training and validation routines for patch matching models.
"""

import torch
import torch.nn as nn
from tqdm import tqdm


def train_epoch_metrics(model, dataloader, optimizer, criterion, device):
    """
    Trains one epoch for a Siamese similarity model (binary classification using BCE).
    """
    model.train()
    total_loss, correct = 0, 0
    for img1, img2, labels in tqdm(dataloader, desc="Training Epoch", leave=False):
        img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(img1, img2).squeeze()
        loss = criterion(outputs, labels.squeeze())
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * img1.size(0)
        correct += (outputs > 0.5).eq(labels.squeeze()).sum().item()
        
    return total_loss / len(dataloader.dataset), correct / len(dataloader.dataset)


def validate_metrics(model, dataloader, criterion, device):
    """
    Validates a Siamese similarity model.
    """
    model.eval()
    total_loss, correct = 0, 0
    with torch.no_grad():
        for img1, img2, labels in tqdm(dataloader, desc="Validating", leave=False):
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            outputs = model(img1, img2).squeeze()
            loss = criterion(outputs, labels.squeeze())
            
            total_loss += loss.item() * img1.size(0)
            correct += (outputs > 0.5).eq(labels.squeeze()).sum().item()
            
    return total_loss / len(dataloader.dataset), correct / len(dataloader.dataset)


def train_epoch_classification(model, dataloader, optimizer, criterion, scaler, device):
    """
    Trains one epoch for classification model with Mixed Precision.
    """
    model.train()
    running_loss = 0.0
    correct, total = 0, 0

    for imgs, labels in tqdm(dataloader, desc="Training Epoch", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():  # Mixed Precision
            outputs = model(imgs).logits
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / len(dataloader)
    train_acc = correct / total
    return train_loss, train_acc


def validate_classification(model, dataloader, criterion, device):
    """
    Validates classification model with Mixed Precision.
    """
    model.eval()
    val_loss = 0.0
    correct, total = 0, 0
    
    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc="Validating", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)

            with torch.cuda.amp.autocast():
                outputs = model(imgs).logits
                loss = criterion(outputs, labels)
            val_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss = val_loss / len(dataloader)
    val_acc = correct / total
    return val_loss, val_acc
