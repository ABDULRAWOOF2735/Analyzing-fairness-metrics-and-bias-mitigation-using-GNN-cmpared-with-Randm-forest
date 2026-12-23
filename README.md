# Analysing Fairness Metrics and Bias Mitigation Using Graph Neural Networks Compared with Random Forest Algorithm

## About the Project

This project studies whether Graph Neural Networks (GNNs) are more or less fair than a traditional model when classifying users in a social network. A GNN passes information between linked users, which may also pass along existing bias.

We compare a two-layer **Graph Convolutional Network (GCN)** with a **Random Forest (RF)** baseline on a 20,000-user sample of the Pokec social network. The task is to predict whether a user's age is at least the sample median (23 years). **Gender** is the sensitive attribute and is never used as an input feature. A third model, a **Fair GCN**, adds a demographic parity penalty to the loss.

The experiments use Python in Google Colab.

## Objectives

- Compare a GCN and a Random Forest on the same data split and features.
- Measure group fairness across gender.
- Apply a regularisation-based bias mitigation method to the GCN.
- Analyse how graph sparsity affects the results.

## Key Features

- **Graph model:** Two-layer GCN for node classification.
- **Baseline:** Random Forest trained on node features only.
- **Bias mitigation:** Demographic parity penalty (λ = 0.5).
- **Fairness evaluation:** Demographic parity, equal opportunity and equalized odds differences.
- **Controlled setup:** Same split for all models; both GCNs share seed 42.

## Technologies Used

- Python
- PyTorch and PyTorch Geometric
- Scikit-learn
- Google Colab

## Dataset

The project uses the **Pokec social network** from the [SNAP dataset collection](http://snap.stanford.edu/data).

| Property | Value |
|---|---|
| Users sampled | 20,000 |
| Gender 0 / Gender 1 | 9,875 / 10,125 |
| Edges (undirected) | 3,625 |
| Average degree | about 0.36 |

## Data Preprocessing

1. Keep users aged 13 to 100 with gender recorded as 0 or 1.
2. Randomly sample 20,000 users (seed 42).
3. Keep friendships only when both users are in the sample, and treat them as undirected.
4. Create the binary target: 1 if age ≥ 23, otherwise 0.
5. Extract three features: public profile flag, profile completion percentage and node degree.
6. Split 75/25, stratified by the target (5,000 test users).
7. Standardise features using training-set statistics only.

## System Architecture

```mermaid
flowchart TD
    A[Pokec data from SNAP] --> B[Filtering and random sampling]
    B --> C[Graph construction]
    C --> D[Target and sensitive attribute]
    D --> E[Feature extraction]
    E --> F[75/25 stratified split and standardisation]
    F --> G[Random Forest]
    F --> H[GCN]
    F --> I[Fair GCN]
    G --> J[Performance and fairness evaluation]
    H --> J
    I --> J
    J --> K[Comparison and analysis]
```

## Methodology

### Random Forest
200 trees, maximum depth 15, balanced class weights.

### GCN
- Two graph convolution layers with 32 hidden units each and ReLU activation
- Dropout of 0.3 after the first layer
- Linear output layer with a single logit
- Adam optimiser (learning rate 0.01, weight decay 5×10⁻⁴)
- Binary cross-entropy loss, 80 epochs, decision threshold 0.5

### Fair GCN
The same architecture with an added penalty:

$$\mathcal{L} = \mathcal{L}_{BCE} + \lambda (p_0 - p_1)^2$$

Here p₀ and p₁ are the mean predicted probabilities for training users of gender 0 and gender 1.

## Experimental Scenarios

- **Scenario 1: Random Forest.** A feature-only baseline without neighbour averaging.
- **Scenario 2: GCN.** Adds message passing over the friendship graph.
- **Scenario 3: Fair GCN.** Tests whether the penalty reduces the gender gap.

## Evaluation Metrics

**Performance:** Accuracy, Precision, Recall, F1-Score

**Fairness** (0 means no gap):

| Metric | Meaning |
|---|---|
| Demographic parity difference | Gap in positive prediction rates |
| Equal opportunity difference | Gap in true positive rates |
| Equalized odds difference | Larger of the true positive and false positive rate gaps |

## Results and Screenshots

### 1. Performance

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0.5718 | 0.5764 | 0.6910 | 0.6285 |
| GCN | 0.5932 | 0.5857 | 0.7654 | 0.6636 |
| Fair GCN | 0.5934 | 0.5859 | 0.7654 | 0.6637 |

<img width="1350" height="675" alt="performance" src="https://github.com/user-attachments/assets/89e1b6c2-1ea5-40e5-a90d-3944cf6f8b6c" />

### 2. Fairness

| Model | DP diff | EO diff | Eq. odds diff |
|---|---|---|---|
| Random Forest | 0.0192 | 0.0244 | 0.0244 |
| GCN | 0.0184 | 0.0065 | 0.0065 |
| Fair GCN | 0.0188 | 0.0065 | 0.0068 |

 <img width="1350" height="675" alt="fairness" src="https://github.com/user-attachments/assets/6063ac30-356d-4af0-a187-8558694f2d40" />


### 3. Key Findings

- The GCN scored higher than the Random Forest on all four performance metrics.
- The GCN had a smaller equal opportunity gap (0.0065 vs 0.0244).
- All fairness gaps were below 2.5 percentage points.
- The fairness penalty had almost no effect. A likely but untested reason is that the penalty was too small to influence training.

## Advantages

- Evaluates accuracy and fairness together.
- Compares graph and non-graph models on the same split.
- Uses a lightweight mitigation method.
- Reports negative results openly.

## Limitations

- The graph is very sparse, and most users have no friends in the sample.
- Only three simple features are used, and accuracy stays below 60%.
- Results come from a single run with one seed.
- Only one value of λ was tested.
- The age target is an artificial binary task.
- Fairness is examined for binary gender only.

## Future Enhancements

- Use a denser subgraph or the full Pokec network.
- Add richer node features.
- Repeat experiments across several seeds with confidence intervals.
- Sweep λ to study the accuracy-fairness trade-off.
- Try adversarial debiasing, GraphSAGE and GAT.

## How to Run the Project

1. Open the project notebook in Google Colab: `notebooks/fairness_gnn_vs_rf.ipynb`
2. Install the libraries: `pip install torch torch_geometric scikit-learn pandas numpy`
3. Download the Pokec profile and relationship files from SNAP.
4. Place the files in the location specified in the notebook.
5. Run all cells in order.
6. Review the metrics and graphs.

## Project Structure

```
├── README.md
├── images/
│   ├── performance.png
│   └── fairness.png
└── notebooks/
    └── fairness_gnn_vs_rf.ipynb
```

## Acknowledgement

We thank Saveetha Engineering College for the facilities that supported this research, and SNAP for providing the Pokec dataset.

## Project Team

- Dr. K. Malathi
- Janani S
- Abdul Rawoof
- Manoj R

## License

This project is intended for academic and educational purposes.
