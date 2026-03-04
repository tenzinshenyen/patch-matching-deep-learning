# Patch Matching Deep Learning

A PyTorch-based repository implementing and comparing Siamese neural networks for patch-based image similarity. The project features two core models evaluated on the Tiny ImageNet dataset:

1. **MatchNet**: A custom lightweight 5-layer Convolutional Neural Network connected to a fully-connected Metric Network designed from scratch.
2. **BEiT Similarity Model**: A modern, Siamese network architecture that leverages a pre-trained robust `microsoft/beit-base-patch16-224` backbone.

## Repository Structure

```text
patch-matching-deep-learning/
├── src/
│   └── patch_matching/
│       ├── __init__.py       # Package definition
│       ├── config.py         # Global hyperparameters and configuration
│       ├── data.py           # Datasets, Transformations, and Dataloaders
│       ├── models.py         # Neural network architectures (MatchNet & BEiT)
│       ├── train.py          # Training and validation step logic
│       └── evaluate.py       # Metrics, ROCs, and Confusion Matrices 
├── scripts/
│   ├── train_matchnet.py     # Execute the MatchNet training pipeline
│   ├── train_beit.py         # Execute the BEiT training pipeline
│   └── evaluate_models.py    # Compute performance matrices and test saved models
├── notebooks/                
│   └── implementation_pipeline.ipynb # Raw exploratory notebook output 
├── requirements.txt          # Minimal Python dependencies
└── README.md                 # You are here
```

## Setup & Installation

It is recommended to use a virtual environment. Install dependencies into it:

```bash
pip install -r requirements.txt
```

*(Note: For GPU acceleration, ensure you have the appropriate PyTorch build installed for your CUDA version).*

## Usage

Set PYTHONPATH to your local src directory beforehand.
```bash
# On Linux / Mac
export PYTHONPATH=src

# On Windows PowerShell
$env:PYTHONPATH="src"
```

### 1. Training

Run training directly from the `scripts` folder:

**Train MatchNet:**
```bash
python scripts/train_matchnet.py
```

**Train BEiT:**
```bash
python scripts/train_beit.py
```

These scripts will automatically download the Tiny ImageNet dataset via HuggingFace and cache them. Best models are output and saved to the `models/` directory by default.

### 2. Evaluation
To evaluate your saved models (generates metrics on standard sets and outputs confusion matrix visuals automatically):
```bash
python scripts/evaluate_models.py
```

## Model Details
* **MatchNet Loss**: Optimized using Binary Cross Entropy (BCE) Loss as a standard Siamease setup utilizing image pairs (`ImagePairsDataset`).
* **BEiT Fine Tuning**: Optimized first using Cross Entropy loss natively, utilizing Automatic Mixed Precision (`torch.cuda.amp.autocast`) and then outputs evaluated using cosine-similarity via extraction of CLS tokens on the `base_model.last_hidden_state`.

## License
Refer to `LICENSE` in the root repository.
