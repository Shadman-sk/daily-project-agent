# Bradley-Terry Pairwise Preference Ranker

A self-contained Python implementation of the **Bradley-Terry probability model** for paired comparisons, solved via maximum likelihood estimation using Hunter's **Minorization-Maximization (MM)** algorithm.

## Features

- **Maximum Likelihood Estimation**: Fast, numerically stable MM algorithm with guaranteed convergence.
- **Laplace Prior Smoothing**: Prevents divergence when items have zero losses or zero wins.
- **Elo-Scale Conversion**: Maps fitted latent abilities $\pi_i$ to intuitive Elo ratings ($400 \cdot \log_{10}(\pi_i / \pi_j)$).
- **Head-to-Head Odds**: Estimates calibrated win probabilities $P(i \succ j) = \frac{\pi_i}{\pi_i + \pi_j}$ for any pair.
- **Zero External Dependencies**: Pure Python standard library (`math`, `collections`, `typing`).

## How It Works

In the Bradley-Terry model, each item $i$ possesses a positive latent ability $\pi_i$. The probability that item $i$ is preferred over item $j$ is:

$$P(i \succ j) = \frac{\pi_i}{\pi_i + \pi_j}$$

Given observed win counts $w_{ij}$ and total comparisons $N_{ij} = w_{ij} + w_{ji}$, the MM update rule iteratively refines $\pi$ until convergence:

$$\pi_i^{(t+1)} = \frac{W_i}{\sum_{j \neq i} \frac{N_{ij}}{\pi_i^{(t)} + \pi_j^{(t)}}}, \quad \text{normalized so } \sum_k \pi_k = 1$$

## Quick Start

Run the demo directly:

```bash
python main.py
```

## Example Output

```text
==============================================================
 Bradley-Terry Pairwise Preference Ranker (LLM Arena Demo)
==============================================================

Fitting converged in 16 iterations.
Initial Log-Likelihood: -446.54
Final Log-Likelihood:   -396.12

--- Arena Leaderboard ---
Rank  Model                  Weight (pi)    Rating (Elo)
-------------------------------------------------------
1     Claude-3.5-Sonnet      0.3794         1654.5      
2     GPT-4o                 0.3341         1632.7      
3     Llama-3.1-70B          0.1384         1480.0      
4     Mistral-Large-2        0.0988         1421.6      
5     Gemma-2-9B             0.0493         1301.2      

--- Predicted Head-to-Head Win Odds ---
  Claude-3.5-Sonnet    vs GPT-4o               ->  53.2% win prob
  Claude-3.5-Sonnet    vs Llama-3.1-70B        ->  73.3% win prob
  Claude-3.5-Sonnet    vs Mistral-Large-2      ->  79.3% win prob
  Claude-3.5-Sonnet    vs Gemma-2-9B           ->  88.5% win prob
  GPT-4o               vs Llama-3.1-70B        ->  70.7% win prob
  GPT-4o               vs Mistral-Large-2      ->  77.2% win prob
  GPT-4o               vs Gemma-2-9B           ->  87.1% win prob
  Llama-3.1-70B        vs Mistral-Large-2      ->  58.4% win prob
  Llama-3.1-70B        vs Gemma-2-9B           ->  73.7% win prob
  Mistral-Large-2      vs Gemma-2-9B           ->  66.7% win prob
```
