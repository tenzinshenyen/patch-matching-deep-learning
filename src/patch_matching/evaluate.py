"""
Evaluation and visualization routines for testing model performance.
"""

import torch
import numpy as np
import random
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

def compute_test_embeddings(model, dataset, transform, device, extract_fn_name="extract_features", is_beit=False):
    """
    Precompute and store embeddings for all images in a dataset.
    extract_fn_name handles standard models like MatchNet.
    Set is_beit to True if treating model as a BEiT backbone classifier.
    """
    model.eval()
    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="Computing Test Embeddings"):
            img = dataset[idx]["image"]
            label = dataset[idx]["label"]

            img_tensor = transform(img).unsqueeze(0).to(device)
            
            if is_beit:
                 with torch.cuda.amp.autocast():
                    output = model.base_model(img_tensor).last_hidden_state[:, 0]
                 embedding = output.squeeze(0).cpu().numpy()
            else:
                 extract_fn = getattr(model, extract_fn_name)
                 embedding = extract_fn(img_tensor).squeeze(0).cpu().numpy()
                 
            all_embeddings.append(embedding)
            all_labels.append(label)

    embeddings = np.stack(all_embeddings)
    labels = np.array(all_labels)

    return embeddings, labels


def evaluate_similarity_from_embeddings(embeddings, labels, threshold=0.96, num_pairs=None):
    """
    Evaluate similarity prediction accuracy based on cosine similarity of precomputed embeddings.
    """
    all_preds = []
    all_truths = []
    num_samples = len(labels)

    sampled_pairs = []
    if num_pairs is None:
        print("Preparing full set of pairs (this may take a while)...")
        for i in range(num_samples):
            for j in range(i + 1, num_samples):
                sampled_pairs.append((i, j))
    else:
        while len(sampled_pairs) < num_pairs:
            idx1, idx2 = random.sample(range(num_samples), 2)
            if idx1 != idx2:
                sampled_pairs.append((min(idx1, idx2), max(idx1, idx2)))

    for idx1, idx2 in tqdm(sampled_pairs, desc=f"Evaluating {len(sampled_pairs)} Pairs"):
        emb1 = embeddings[idx1].reshape(1, -1)
        emb2 = embeddings[idx2].reshape(1, -1)

        score = cosine_similarity(emb1, emb2)[0][0]
        
        pred_similar = 1 if score > threshold else 0
        true_similar = 1 if labels[idx1] == labels[idx2] else 0

        all_preds.append(pred_similar)
        all_truths.append(true_similar)

    acc = accuracy_score(all_truths, all_preds)
    print(f"✅ Final Similarity Prediction Accuracy: {acc:.4f}")

    cm = confusion_matrix(all_truths, all_preds)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Different", "Same"])
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    plt.title("Confusion Matrix (Similarity Prediction)")
    plt.grid(False)
    plt.savefig("similarity_confusion_matrix.png")
    print("Saved matrix to similarity_confusion_matrix.png")
    
    return acc, cm


def plot_confusion_matrix_classification(model, dataloader, device, classes=None):
    """
    Plot confusion matrix for a classification task.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc="Evaluating for Confusion Matrix"):
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.cuda.amp.autocast():
                outputs = model(imgs).logits
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation="vertical")
    plt.title("Confusion Matrix (Classification Task)")
    plt.grid(False)
    plt.savefig("classification_confusion_matrix.png")
    return cm
