cat << 'EOF' > README.md
# HypOPTIMA: Geometric Manifold Learning for Medical Imaging

**HypOPTIMA** is a research framework designed to evaluate the impact of different mathematical manifolds, **Euclidean**, **Spherical**, and **Hyperbolic**, on the representation learning of OCT (Optical Coherence Tomography) images.

By leveraging non-Euclidean geometries with **Vision Transformers (ViT)** and **DINO** backbones, this project captures hierarchical and structural complexities in retinal pathologies that traditional flat geometries often miss.

## 📋 Pathology Labels

The framework utilizes a strict mapping in `src/utils/enums.py` to ensure consistent labeling across training and visualization.

| ID  | Name |  Clinical Description    |
|-------|-----|-------|
| 0 | CNV1  | Choroidal Neovascularization Type 1 |
| 1 | CNV2  | Choroidal Neovascularization Type 2 |
| 2 | CNV3  | Choroidal Neovascularization Type 3 |
| 3 | DME  | Diabetic Macular Edema |
| 4 | GA  | Geographic Atrophy |
| 5 | HEALTHY  | No Pathology Detected |
| 6 | IAMD  | Intermediate Age-related Macular Degeneration |
| 7 | RVO  | Retinal Vein Occlusion |
| 8 | STARGARDT  | Stargardt Disease / Juvenile Macular Dystrophy |





## 🚀 Key Features
* **Geometric Diversity:** Support for Euclidean, Spherical (Hypersphere), and Hyperbolic (Poincaré Disk) embedding spaces.
* **State-of-the-Art Backbones:** Evaluation of ViT and DINO (Self-Supervised) architectures.
* **Confidence-Aware Visualization:** Spherical plots use logit-norm scaling to represent model certainty via radius.
* **Comparative Analytics:** Automated generation of Delta Confusion Matrices to show "Geometric Gain" over Euclidean baselines.

---

## 🛠 Installation & Usage

```bash
# Clone the repository
git clone [https://github.com/your-username/HypOPTIMA.git](https://github.com/your-username/HypOPTIMA.git)
cd HypOPTIMA

# Install required packages
pip install -r requirements.txt

# Run training of config.yaml
python main.py experiment=ExperimentName

# Run bulk evaluation for all experiments
python evaluate.py

# Run evaluation for one experiment
python evaluate.py --experiment=ExperimentName

```
## 📊 Visualization

1. Global Class Performance
The framework generates a comparative class accuracy bar chart across all experiments.

2. Manifold Projections
Euclidean Surface: Embeddings are projected onto the 2D plane.
Spherical Surface: Embeddings are projected onto the 2D unit circle boundary. 
Hyperbolic Surface: Embeddings are projected onto the Poincaré Disk.


## 🧪 Metrics & Summary
Results are automatically aggregated into `results/evaluation_summary.csv.`


## 📂 Project Structure
HypOPTIMA/
├── evaluate.py                 # Main entry point for model evaluation and bulk analysis
├── evaluation_summary.csv      # Generated summary of metrics across all experiments
├── results/                    # Root directory for all experimental outputs
│   ├── baselines/              # Stores Euclidean .npy files for Delta CM generation
│   └── [EXPERIMENT_NAME]/      # e.g., SphDINO_normal
│       ├── .hydra/             # Hydra configuration snapshots
│       ├── models/             # Best model and last saved model checkpoints
│       └── plots/              # Generated visualizations
│           ├── embedding_projection.png
│           ├── confusion_matrix.png
│           ├── delta_geometric_gain.png
│           └── class_distances_encoder.png
├── src/
│   ├── data/
│   │   ├── augmentations.py            # Transformation pipelines (Normal, Light, etc.)
│   │   ├── sampler.py                  # Sampling logic (UniqueSubsetSampler, AllClassesKSampler)
│   │   └── dataset_builder.py          # NineClassesDataset and NineClassesDatasetLoader logic
│   ├── model/
│   │   ├── transformer.py              # Logic to build the ViT/DINO encoder based models
│   │   ├── tools.py                    # Model wraper logic
│   │   ├── hyperbolic.py               # ToPoincare module
│   │   └── factory                     # Logic to get the model
│   ├── utils/
│   │   ├── hyperbolic_functions.py     # Hyperbolic mathematical module
│   │   └── enums.py                    # Central hub: Space, NineClassesLabel,Augmentation
│   ├── trainer.py                      # Training logic
│   ├── losses.py                       # Loss functions and extractor
│   ├── evaluator.py                    # Diagnostic logic (Recall@k, ROC-AUC, Manifold distances)
│   └── visualizer.py                   # Plotting engine 
├── requirements.txt                    # Project dependencies
└── README.md                           # Project documentation
