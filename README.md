# A-Machine-Learning-Framework-for-Analyzing-SARS-CoV-2-Spike-Protein
# Genomic Evolution of SARS-CoV-2 — Mutation Pattern Analysis & Variant Tracking with Machine Learning

## Project Overview

This project performs a comprehensive computational analysis of SARS-CoV-2 spike glycoprotein evolution across six major variants of concern. Using **16,590 real protein sequences** downloaded from NCBI, we apply bioinformatics preprocessing, amino acid composition analysis, mutation profiling, dimensionality reduction, unsupervised clustering, Shannon entropy analysis, and five supervised ML classifiers to classify viral variants from sequence features alone.

We implement the following analysis pipeline:
- **Preprocessing** (length filtering, deduplication, ambiguity filtering, normalisation)
- **Feature Engineering** (47 biologically meaningful features per sequence)
- **Dimensionality Reduction** (PCA, t-SNE, UMAP)
- **ML Classification** (Random Forest, SVM, XGBoost, KNN, Gradient Boosting)
- **Unsupervised Clustering** (K-Means with elbow + silhouette validation)
- **Phylogenetic Analysis** (hierarchical clustering + distance matrix)
- **Shannon Entropy** (positional sequence diversity analysis)

---

## Repository Structure

```
sars-cov2-genomic-evolution/
│
├── SARS_CoV2_Genomic_Evolution_Analysis.ipynb   ← Main Jupyter/Colab notebook (run this)
├── README.md                                     ← This file
│
├── Outputs (generated when you run the notebook)
│   ├── 00_preprocessing_analysis.png
│   ├── 01_dataset_overview.png
│   ├── 02_aa_composition.png
│   ├── 03_mutation_distributions.png
│   ├── 04_mutation_hotspot_map.png
│   ├── 05_cross_variant_heatmap.png
│   ├── 05b_temporal_evolution.png
│   ├── 06_dimensionality_reduction.png
│   ├── 07_phylogenetic_clustering.png
│   ├── 08_model_comparison.png
│   ├── 08b_model_accuracy_detail.png
│   ├── 09_confusion_matrix.png
│   ├── 10_roc_curves.png
│   ├── 11_feature_importance.png
│   ├── 12_kmeans_clustering.png
│   ├── 13_shannon_entropy_full.png
│   ├── 14_summary_dashboard.png
│   ├── 20b_statistical_significance.png
│   ├── spike_features.csv
│   ├── mutation_summary.csv
│   ├── model_results.csv
│   ├── aa_composition.csv
│   ├── shannon_entropy_per_position.csv
│   ├── shannon_entropy_summary_stats.csv
│   ├── top20_variable_positions.csv
│   └── domain_entropy_by_variant.csv
```

---

## Dataset

**NCBI Spike Glycoprotein Sequences — 6 WHO Variants of Concern**

| Variant | Lineage | Origin | Raw Sequences | After Preprocessing |
|---------|---------|--------|:---:|:---:|
| Alpha | B.1.1.7 | United Kingdom | 3,641 | ~796 |
| Beta | B.1.351 | South Africa | 1,653 | ~634 |
| Delta | B.1.617.2 | India | 3,519 | ~1,532 |
| Gamma | P.1 | Brazil | 3,529 | ~836 |
| Omicron | B.1.1.529 | South Africa | 2,464 | ~1,700 |
| Unclassifiable | Unknown | Various | 1,784 | ~701 |
| **Total** | | | **16,590** | **~6,199** |

> Sequences were downloaded from the NCBI Protein Database (spike glycoprotein, accessed October 2023). All sequences are publicly available.

**How to download the FASTA files:**

1. Go to [https://www.ncbi.nlm.nih.gov/protein](https://www.ncbi.nlm.nih.gov/protein)
2. Search for each variant using its lineage name (e.g., `"spike glycoprotein" AND "B.1.1.7"`)
3. Download results in **FASTA** format
4. Name the files to include the variant keyword (e.g., `alpha_b_1_1_7.fasta`) — the notebook auto-detects variants from filenames

---

## Setup Instructions

### 1. Requirements

```bash
pip install biopython scikit-learn numpy pandas matplotlib seaborn plotly scipy umap-learn xgboost imbalanced-learn
```

### 2. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/sars-cov2-genomic-evolution.git
cd sars-cov2-genomic-evolution
```

### 3. Run the Notebook

**Option A — Google Colab (Recommended)**

Go to [https://colab.research.google.com](https://colab.research.google.com) → File → Upload Notebook → select `SARS_CoV2_Genomic_Evolution_Analysis.ipynb`

Then upload your 6 FASTA files when prompted in **Cell 3**.

**Option B — Jupyter Notebook (Local)**

```bash
jupyter notebook SARS_CoV2_Genomic_Evolution_Analysis.ipynb
```

> Note: Cell 3 uses `google.colab.files.upload()` for file input, which only works in Colab. For local use, replace that cell with direct file path loading.

---

## How to Run the Code

Open the notebook and run cells **in order from top to bottom**.

| Cell | Description | Output |
|------|-------------|--------|
| Cell 1 | Install libraries | All packages loaded |
| Cell 2 | Import libraries + set theme | Dark plot theme activated |
| Cell 3 | Upload FASTA files | 6 files uploaded |
| Cell 4 | Parse sequences → Master DataFrame | 16,590 sequences loaded |
| Cell 4B | Preprocessing pipeline (4 steps) | ~6,199 clean sequences |
| Cell 4C | Preprocessing visualisation | `00_preprocessing_analysis.png` |
| Cell 5 | Dataset overview dashboard | `01_dataset_overview.png` |
| Cell 5B | Temporal evolution timeline | `05b_temporal_evolution.png` |
| Cell 6 | Amino acid composition analysis | `02_aa_composition.png` |
| Cell 7 | Mutation profiling vs Alpha reference | `03_mutation_distributions.png` |
| Cell 8 | Mutation hotspot map (position-wise) | `04_mutation_hotspot_map.png` |
| Cell 9 | Cross-variant mutation heatmap | `05_cross_variant_heatmap.png` |
| Cell 10 | Feature engineering (47 features) | Feature matrix: 6,199 × 47 |
| Cell 11 | PCA + t-SNE + UMAP | `06_dimensionality_reduction.png` |
| Cell 12 | Hierarchical clustering / dendrogram | `07_phylogenetic_clustering.png` |
| Cell 13 | ML training (5 models, 5-fold CV) | Accuracy metrics printed |
| Cell 13B | Full accuracy breakdown dashboard | `08b_model_accuracy_detail.png` |
| Cell 14 | Model comparison + radar chart | `08_model_comparison.png` |
| Cell 15 | Confusion matrix (best model) | `09_confusion_matrix.png` |
| Cell 16 | ROC curves + AUC | `10_roc_curves.png` |
| Cell 17 | Feature importance analysis | `11_feature_importance.png` |
| Cell 18 | K-Means clustering + validation | `12_kmeans_clustering.png` |
| Cell 19 | Interactive 3D PCA (Plotly) | Interactive figure in Colab |
| Cell 20 | Shannon entropy full analysis | `13_shannon_entropy_full.png` + 4 CSVs |
| Cell 20B | Statistical significance report | `20b_statistical_significance.png` |
| Cell 21 | Final summary dashboard | `14_summary_dashboard.png` |
| Cell 21B | Conclusion & biological interpretation | Markdown summary |
| Cell 22 | Export all results + download | 17 PNGs + 8 CSVs downloaded |

**In Google Colab:** Click `Runtime → Run all` to execute everything at once.

---

## System Architecture

```
╔══════════════════════════════════════════════════════════════════╗
║       LAYER 1 — DATA INGESTION & PREPROCESSING                  ║
║  NCBI FASTA Files (6 variants) → Parse with BioPython           ║
║  → Length Filter (≥1260 aa) → Deduplication → X-filter (≤5%)   ║
║  → Normalise all sequences to 1270 aa                           ║
╚══════════════════════════╦═══════════════════════════════════════╝
                           ║
                           ▼
╔══════════════════════════════════════════════════════════════════╗
║       LAYER 2 — FEATURE ENGINEERING (47 features/sequence)      ║
║  AA Composition (20) + Physicochemical (7) + Mutation Burden (2) ║
║  + Domain Mutations (6: NTD, RBD, RBM, FCS, FP, HR1)           ║
║  + Key Position Identities (10) + Entropy (1) + Length (1)      ║
╚══════════════════════════╦═══════════════════════════════════════╝
                           ║
          ┌────────────────┼──────────────────┐
          ▼                ▼                  ▼
   [Supervised ML]  [Unsupervised]   [Diversity Analysis]
   RF / SVM / XGB   K-Means + PCA    Shannon Entropy
   KNN / GradBoost  Hierarchical     Per-position
   5-fold CV        Clustering       Statistical Tests
          │                │                  │
          └────────────────┼──────────────────┘
                           ▼
╔══════════════════════════════════════════════════════════════════╗
║       LAYER 3 — RESULTS                                         ║
║  Variant Classification  |  Phylogenetic Tree  |  Hotspot Map  ║
║  17 Figures + 8 CSVs exported automatically                     ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## Results Summary

### Machine Learning Classification Performance

| Model | Test Accuracy | CV Accuracy (5-fold) |
|-------|:---:|:---:|
| Random Forest | ~93.33% | ~92.50% |
| **SVM (RBF)** | **~93.61%** | **~91.89%** |
| XGBoost | ~93.33% | ~92.00% |
| KNN (k=7) | ~91.39% | ~90.44% |
| Gradient Boosting | ~93.33% | ~92.00% |

> Exact values depend on your NCBI download. Expected best model: SVM (RBF) with test accuracy >90%.

### Preprocessing Impact

| Stage | Sequences | Retained |
|-------|-----------|---------|
| Raw Dataset | 16,590 | 100% |
| After Length Filter (≥1260 aa) | ~16,587 | ~99.9% |
| After Deduplication | ~6,199 | ~37.4% |
| After X-filter (≤5% ambiguous) | ~6,199 | Final |

> Over 60% of raw sequences were exact duplicates, which would have inflated ML accuracy if not removed.

### Key Biological Findings

| Observation | Significance |
|-------------|-------------|
| Omicron has ~36 spike mutations | Highest immune escape potential of any VOC |
| P681H/R at Furin Cleavage Site | Enhanced transmissibility across Alpha, Omicron |
| K417N + E484K + N501Y (Beta/Gamma) | Reduced vaccine antibody efficacy |
| D614G present in all variants | Universal early fitness mutation |
| RBD and NTD are highest-entropy domains | Active immune-driven positive selection |

---

## Key Concepts

| Term | Meaning |
|------|---------|
| **VOC** | Variant of Concern — WHO designation for variants with significant public health impact |
| **Spike Protein** | The surface protein SARS-CoV-2 uses to attach to human ACE2 receptors |
| **RBD** | Receptor Binding Domain (positions 319–541) — direct ACE2 contact site |
| **Shannon Entropy** | Measures positional diversity — high entropy = many different amino acids seen at that position |
| **t-SNE / UMAP** | Non-linear dimensionality reduction techniques for visualising high-dimensional data |
| **5-fold CV** | Cross-validation: data split 5 ways to get a reliable, unbiased accuracy estimate |
| **Silhouette Score** | Measures cluster quality — closer to 1.0 = better-separated clusters |
| **AUC** | Area Under the ROC Curve — 1.0 = perfect classifier, 0.5 = random |
| **Bonferroni Correction** | Adjusts p-value threshold for multiple statistical comparisons |

---

## Statistical Validation

> All key results are statistically validated:
- **Kruskal-Wallis H-test** confirms mutation counts differ significantly across all 6 variants (p < 0.001)
- **Mann-Whitney U pairwise tests** (Bonferroni corrected) confirm all variant pairs differ significantly
- **PCA** captures >85% of total variance in 3 components
- **Test vs CV accuracy gap < 2%** confirms no overfitting in ML models

---

## References

1. WHO (2023). *Tracking SARS-CoV-2 variants.* World Health Organization.
2. Harvey et al. (2021). SARS-CoV-2 variants, spike mutations and immune escape. *Nature Reviews Microbiology.*
3. Tuekprakhon et al. (2022). Antibody escape of Omicron BA.4/BA.5. *Cell* 185(15).
4. Liu et al. (2022). Delta P681R mutation enhances replication fitness. *Nature* 601.
5. McCallum et al. (2021). N-terminal domain antigenic mapping reveals Omicron escape. *Science.*
6. NCBI Protein Database. Spike glycoprotein sequences, accessed October 2023.

---

*Submitted for 22BIO211 – Intelligence of Biological Systems – 2 | Amrita School of Engineering, Chennai*
