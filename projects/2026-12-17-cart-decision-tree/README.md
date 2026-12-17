# Pure Python CART Decision Tree Classifier

A zero-dependency, readable implementation of the Classification and Regression Tree (CART) algorithm using Gini Impurity, featuring tree visualization and normalized feature importance extraction.

## What It Does

- **Gini-Based Splitting**: Iteratively identifies the optimal feature and threshold maximizing the reduction in Gini impurity at each node.
- **Depth & Leaf Constraints**: Supports configurable `max_depth` and `min_samples_split` stopping criteria to prevent overfitting.
- **ASCII Hierarchy Visualizer**: Displays the trained decision boundaries directly in the terminal with sample counts and branch indicators (`True` vs `False`).
- **Feature Importance**: Computes normalized feature importance based on the aggregate weighted Gini impurity reduction contributed by each attribute.
- **Standard Library Only**: Requires no external dependencies (`numpy`, `scipy`, or `scikit-learn`).

## How to Run

```bash
python main.py
```

## Example Output

```text
============================================================
CART DECISION TREE STRUCTURE
============================================================
R: [Credit Score <= 576.70] (samples=120, gini=0.47)
  T: [Annual Income ($k) <= 126.30] (samples=47, gini=0.08)
    T: -> Predict: Deny (samples=44, gini=0.00)
    F: [Age <= 40.50] (samples=3, gini=0.44)
      T: -> Predict: Approve (samples=2, gini=0.00)
      F: -> Predict: Deny (samples=1, gini=0.00)
  F: [Annual Income ($k) <= 41.25] (samples=73, gini=0.34)
    T: [Credit Score <= 697.05] (samples=13, gini=0.46)
      T: -> Predict: Deny (samples=9, gini=0.00)
      F: -> Predict: Approve (samples=4, gini=0.00)
    F: -> Predict: Approve (samples=60, gini=0.10)

============================================================
TEST EVALUATION (Samples: 40)
Accuracy: 95.00%
------------------------------------------------------------
FEATURE IMPORTANCES (Normalized Gini Reduction):
  Age                 :  1.32% | 
  Annual Income ($k)  : 40.55% | ############
  Credit Score        : 58.13% | #################
```
