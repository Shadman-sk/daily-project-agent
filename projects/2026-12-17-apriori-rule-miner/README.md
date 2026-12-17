# Apriori Association Rule Miner

A zero-dependency, pure Python implementation of the classic **Apriori Algorithm** for frequent itemset discovery and association rule mining.

## What It Does

1. **Frequent Itemset Mining**: Implements candidate generation and subset pruning ($L_{k-1} \bowtie L_{k-1}$) governed by the downward-closure (anti-monotonicity) property.
2. **Association Rule Discovery**: Decomposes frequent itemsets into antecedent $\to$ consequent rules.
3. **Rule Evaluation Metrics**:
   - **Support**: Frequency of itemset occurrence across the entire dataset.
   - **Confidence**: Conditional probability $P(Consequent \mid Antecedent)$.
   - **Lift**: Ratio of observed co-occurrence to expected co-occurrence if items were independent ($Lift > 1$ implies strong positive association).

## How to Run

Requires Python 3.8+ and no external packages:

```bash
python main.py
```

## Example Output

```text
========================================================================
APRIORI MINING RESULTS (min_support=0.3, min_confidence=0.6)
========================================================================
Transactions Processed: 10
Frequent Itemsets Found: 7
  - Size 1: 4 itemsets
  - Size 2: 3 itemsets

Top Discovered Association Rules:
Rule                                   | Support  | Confidence | Lift  
------------------------------------------------------------------------
{chips} => {beer}                      | 0.30     | 1.00       | 3.33  
{beer} => {chips}                      | 0.30     | 1.00       | 3.33  
{butter} => {bread}                    | 0.40     | 1.00       | 1.25  
{milk} => {bread}                      | 0.40     | 1.00       | 1.25  
{butter} => {milk}                     | 0.30     | 0.75       | 1.88  
{milk} => {butter}                     | 0.30     | 0.75       | 1.88  
========================================================================
```
