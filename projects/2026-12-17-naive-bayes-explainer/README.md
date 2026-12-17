# Explainable Naive Bayes Text Classifier

A zero-dependency Python implementation of a Multinomial Naive Bayes text classifier featuring token-level log-odds attribution. It not only classifies text into categories but also shows exactly which words influenced the decision and by how much.

## What It Does

- **Multinomial Naive Bayes with Laplace Smoothing**: Handles unseen vocabulary gracefully without zero-probability errors.
- **Log-Odds Token Attribution**: Computes the per-token Log-Likelihood Ratio (LLR), representing each word's contribution to tilting the odds toward class A versus class B.
- **Explainability (XAI)**: Visualizes the most influential tokens per classification, providing human-interpretable rationale for predictions.

## How to Run

No external packages required. Run using Python 3.8+:

```bash
python main.py
```

## Example Output

```text
========================================================================
 EXPLAINABLE NAIVE BAYES CLASSIFIER
 Trained on 10 documents across classes: billing vs technical
 Vocabulary size: 48 unique terms
========================================================================

[Test Case 1]
Text: "Subscription invoice was paid but API deploy server is throwing crash error"
Prediction: TECHNICAL (Confidence: 68.32%)
P(billing) = 0.317 | P(technical) = 0.683
Top Token Evidence (Log-Likelihood Ratio toward technical [+]/billing [-]):
  crash          +1.41  |########            | -> technical
  error          +1.00  |######              | -> technical
  server         +1.00  |######              | -> technical
  deploy         +1.00  |######              | -> technical
  invoice        -1.39  |########            | -> billing

[Test Case 2]
Text: "Refund request: the database charged my credit card twice after cluster timeout"
Prediction: BILLING (Confidence: 77.29%)
P(billing) = 0.773 | P(technical) = 0.227
Top Token Evidence (Log-Likelihood Ratio toward technical [+]/billing [-]):
  card           -1.39  |########            | -> billing
  credit         -1.39  |########            | -> billing
  charged        -1.39  |########            | -> billing
  refund         -1.39  |########            | -> billing
  cluster        +1.00  |######              | -> technical
========================================================================
```
