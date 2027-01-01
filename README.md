# Daily Project Agent

A zero-cost agent that writes one small, self-contained AI/Python mini-project every day and commits it to this repo.

## How it works

1. A GitHub Actions cron job (`0 6 * * *`, 06:00 UTC) runs `agent.py`. You can also trigger it manually from the **Actions** tab (`workflow_dispatch`).
2. `agent.py` lists existing folders in `projects/` and sends them to the Gemini API so ideas are never repeated.
3. Gemini returns a JSON object (`folder_name`, `title`, `description`, `files`).
4. Every generated `.py` file is checked with `python -m py_compile`. On errors, the traceback is sent back to Gemini to fix (max 3 attempts). If all attempts fail, the run exits non-zero and nothing is committed.
5. API 429/5xx responses are retried with exponential backoff.
6. Each day it generates a random 5–20 projects (override with repo variables `MIN_PROJECTS` / `MAX_PROJECTS`), committing each one separately as the repo owner so the commits count toward the contribution graph.

## Setup

1. Get a free API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. In your repo: **Settings → Secrets and variables → Actions → New repository secret**. Name: `GEMINI_API_KEY`, value: your key.
3. **Settings → Actions → General → Workflow permissions** → select **Read and write permissions** → Save.
4. (Optional) To change the model, add a repository **variable** (Settings → Secrets and variables → Actions → Variables) named `GEMINI_MODEL`. Default: `gemini-3.8-flash`.
5. Run it once from **Actions → Daily Project → Run workflow**.

## Local run

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your-key   # PowerShell: $env:GEMINI_API_KEY="your-key"
python agent.py
```

## Generated Projects

| Date | Project | Description |
| --- | --- | --- |
| 2026-12-17 | [JSON Schema & Data Profiler](projects/2026-12-17-json-schema-profiler/) | Infer typed schema contracts, nullability rates, value boundaries, and low-cardinality enums from heterogeneous JSON streams using only Python's standard library. |
| 2026-12-17 | [MinHash LSH Near-Duplicate Text Deduplicator](projects/2026-12-17-minhash-lsh-dedup/) | Detects near-duplicate documents at scale using MinHash signatures and banded Locality Sensitive Hashing without pairwise O(N^2) comparisons. |
| 2026-12-17 | [Minimal Byte-Pair Encoding (BPE) Tokenizer](projects/2026-12-17-byte-pair-tokenizer/) | A pure Python, zero-dependency byte-level BPE tokenizer implementing corpus training, subword merge rules, token encoding, and lossless decoding. |
| 2026-12-17 | [Fuzzy Trie Search Engine](projects/2026-12-17-fuzzy-trie-search/) | A memory-efficient Trie supporting fast approximate string matching via recursive dynamic-programming Levenshtein distance. |
| 2026-12-17 | [Feature Drift Detector (PSI)](projects/2026-12-17-feature-drift-detector/) | A lightweight ML monitoring tool that detects numerical and categorical covariate shift between baseline and production datasets using Population Stability Index (PSI). |
| 2026-12-17 | [TextRank Extractive Summarizer & Keyword Extractor](projects/2026-12-17-textrank-summarizer/) | A pure Python implementation of the graph-based TextRank algorithm for unsupervised extractive text summarization and keyword extraction. |
| 2026-12-17 | [BM25 Ranked Search Engine & Snippet Generator](projects/2026-12-17-bm25-ranked-search/) | A lightweight, dependency-free Okapi BM25 search engine with document indexing, relevance ranking, and contextual snippet extraction. |
| 2026-12-17 | [Aho-Corasick Multi-Pattern Keyword Matcher](projects/2026-12-17-aho-corasick-scanner/) | A pure-Python implementation of the Aho-Corasick automaton for simultaneous O(N+M) dictionary matching, PII tagging, and text redaction. |
| 2026-12-17 | [Apriori Association Rule Miner](projects/2026-12-17-apriori-rule-miner/) | A pure Python implementation of the Apriori algorithm for frequent itemset mining and association rule discovery with support, confidence, and lift metrics. |
| 2026-12-17 | [Isolation Forest Anomaly Detector](projects/2026-12-17-isolation-forest-detector/) | A pure Python implementation of the Isolation Forest algorithm for unsupervised anomaly detection without external dependencies. |
| 2026-12-17 | [Explainable Naive Bayes Text Classifier](projects/2026-12-17-naive-bayes-explainer/) | A lightweight text classifier with Laplace smoothing that provides token-level log-odds attributions explaining why each prediction was made. |
| 2026-12-17 | [Viterbi HMM Sequence Tagger](projects/2026-12-17-viterbi-sequence-tagger/) | A self-contained Hidden Markov Model sequence tagger using the Viterbi decoding algorithm and log-space Laplace smoothing. |
| 2026-12-17 | [Dynamic Time Warping (DTW) Sequence Aligner](projects/2026-12-17-dtw-sequence-aligner/) | Aligns time-series sequences of varying speeds and detects matching sub-patterns using Sakoe-Chiba constrained Dynamic Time Warping. |
| 2026-12-17 | [Hierarchical Agglomerative Clusterer with ASCII Dendrogram](projects/2026-12-17-hierarchical-agglomerative-clusterer/) | A zero-dependency hierarchical agglomerative clustering engine supporting multiple linkage criteria with ASCII dendrogram visualization and flat cluster cutting. |
| 2026-12-17 | [Count-Min Sketch & Heavy Hitters Streaming Frequency Tracker](projects/2026-12-17-count-min-heavy-hitters/) | Estimate item frequencies and track top-k heavy hitters across massive streaming data in bounded memory using Count-Min Sketch and a min-heap. |
| 2026-12-17 | [2D Kalman Trajectory Tracker & Dead Reckoning](projects/2026-12-17-kalman-trajectory-tracker/) | A zero-dependency 2D kinematics Kalman filter that fuses noisy sensor measurements, estimates velocity, and maintains tracking through signal dropouts. |
| 2026-12-17 | [Pure Python CART Decision Tree Classifier](projects/2026-12-17-cart-decision-tree/) | A lightweight classification and regression tree (CART) trained using Gini impurity with ASCII tree visualization and feature importance computation. |
| 2026-12-17 | [1D Gaussian Mixture Model with Expectation-Maximization](projects/2026-12-17-gmm-em-clustering/) | Decomposes multimodal data distributions into distinct Gaussian sub-populations using pure-Python Expectation-Maximization. |
| 2026-12-17 | [Multi-Armed Bandit Policy Evaluator](projects/2026-12-17-bandit-policy-evaluator/) | Simulates and benchmarks exploration-exploitation strategies (Thompson Sampling, UCB1, and Epsilon-Greedy) with Bayesian posteriors and regret tracking. |
| 2026-12-18 | [K-D Tree Spatial Index & Nearest Neighbor Search](projects/2026-12-18-kd-tree-spatial-index/) | A lightweight, dependency-free k-d tree implementation featuring k-nearest neighbors, radius search, and prune-efficiency tracking against brute-force search. |
| 2026-12-18 | [Cuckoo Filter Approximate Set Membership](projects/2026-12-18-cuckoo-filter/) | A space-efficient probabilistic set filter supporting item insertion, lookup, and dynamic deletion via partial-key cuckoo hashing. |
| 2026-12-18 | [HyperLogLog Cardinality Estimator](projects/2026-12-18-hyperloglog-cardinality-estimator/) | Estimate distinct item counts across large data streams with logarithmic memory using Flajolet's HyperLogLog algorithm with sketch merging. |
| 2026-12-18 | [Critical Path Method (CPM) DAG Pipeline Analyzer](projects/2026-12-18-critical-path-analyzer/) | Calculates forward/backward schedule passes, total float (slack), and the critical path for directed acyclic task networks with ASCII Gantt visualization. |
| 2026-12-18 | [Micro Autodiff Engine](projects/2026-12-18-micro-autodiff-engine/) | A lightweight reverse-mode automatic differentiation engine with dynamic computation graphs, numerical gradient checking, and a mini neural network optimizer. |
| 2026-12-18 | [Markov Decision Process (MDP) Solver & Policy Optimizer](projects/2026-12-18-mdp-gridworld-solver/) | Solves stochastic decision problems via Value Iteration and Policy Iteration with an ASCII policy and value map generator. |
| 2026-12-18 | [Holt-Winters Exponential Smoothing Forecaster](projects/2026-12-18-holt-winters-forecaster/) | A pure-Python triple exponential smoothing forecaster with additive seasonality, automated parameter grid search, and prediction intervals. |
| 2026-12-18 | [Consistent Hashing Ring with Virtual Nodes](projects/2026-12-18-consistent-hash-ring/) | A consistent hashing ring with virtual nodes for distributed key routing, featuring partition balance metrics and churn-minimal rebalancing analysis. |
| 2026-12-18 | [Rapidly-exploring Random Tree (RRT) Path Planner](projects/2026-12-18-rrt-path-planner/) | Plans collision-free 2D navigation paths around geometric obstacles using Rapidly-exploring Random Trees with greedy path shortcutting and an ASCII map visualizer. |
| 2026-12-18 | [Simplex Linear Optimizer](projects/2026-12-18-simplex-linear-optimizer/) | A pure-Python Simplex tableau solver for canonical linear programs that computes optimal allocations and shadow prices without external dependencies. |
| 2026-12-18 | [Hopfield Network Associative Memory](projects/2026-12-18-hopfield-associative-memory/) | A discrete Hopfield neural network that stores bipolar binary patterns and recovers clean memories from noisy or corrupted inputs via energy minimization. |
| 2026-12-18 | [Myers Diff Engine](projects/2026-12-18-myers-diff-engine/) | An implementation of Myers' O(ND) difference algorithm that computes minimal edit scripts and formats standard unified diffs from scratch. |
| 2026-12-18 | [Log-Structured Merge-Tree (LSM-Tree) Storage Engine](projects/2026-12-18-lsm-tree-storage-engine/) | A lightweight, zero-dependency LSM-Tree key-value engine featuring in-memory memtables, immutable SSTable disk flushes, tombstone deletions, and k-way compaction. |
| 2026-12-18 | [Collapsed Gibbs Latent Dirichlet Allocation (LDA)](projects/2026-12-18-collapsed-gibbs-lda/) | A pure-Python implementation of Collapsed Gibbs Sampling for Latent Dirichlet Allocation (LDA) unsupervised topic modeling. |
| 2026-12-18 | [Reservoir Stream Sampler with Priority Decay](projects/2026-12-18-reservoir-stream-sampler/) | Implements classic Algorithm R and time-decayed priority reservoir sampling (Algorithm A-Res) for bounded-memory representative sampling over infinite data streams. |
| 2026-12-19 | [Wave Function Collapse Procedural Map Generator](projects/2026-12-19-wave-function-collapse/) | Generates continuous 2D procedural biomes using the Wave Function Collapse algorithm with constraint propagation and minimum-entropy heuristic. |
| 2026-12-19 | [Monte Carlo Tree Search (MCTS) Engine](projects/2026-12-19-monte-carlo-tree-search/) | An upper-confidence-bound Monte Carlo Tree Search (MCTS) decision engine that plays Connect Four with rollout simulations and step-by-step decision statistics. |
| 2026-12-19 | [Probabilistic CYK Syntactic Chart Parser](projects/2026-12-19-pcfg-cyk-parser/) | An exact Cocke-Younger-Kasami (CYK) dynamic programming parser that finds the most probable parse tree for ambiguous natural language sentences under a Probabilistic Context-Free Grammar (PCFG). |
| 2026-12-19 | [Edmonds-Karp Max-Flow and Min-Cut Analyzer](projects/2026-12-19-edmonds-karp-flow-cut/) | Computes maximum network flow and pinpoints critical min-cut bottlenecks using the Edmonds-Karp augmenting path algorithm. |
| 2026-12-19 | [DPLL Boolean SAT Solver](projects/2026-12-19-dpll-sat-solver/) | A lightweight Davis-Putnam-Logemann-Loveland (DPLL) Boolean satisfiability solver with unit propagation and backtracking search. |
| 2026-12-19 | [Monte Carlo Localization (Particle Filter) Tracker](projects/2026-12-19-particle-filter-tracker/) | Estimates 2D robot position from noisy odometry and landmark range measurements using a particle filter with systematic resampling. |
| 2026-12-19 | [Hungarian Assignment Solver](projects/2026-12-19-hungarian-assignment-solver/) | An optimal bipartite matching and linear sum assignment engine implementing the Hungarian (Kuhn-Munkres) algorithm with dual potentials. |
| 2026-12-19 | [Skip List Ordered Indexer](projects/2026-12-19-skip-list-indexer/) | An in-memory probabilistic skip list indexer providing O(log n) point lookups, dynamic updates, range scans, and structural ASCII visualization. |
| 2026-12-20 | [T-Digest Streaming Quantile Estimator](projects/2026-12-20-tdigest-streaming-quantiles/) | An accurate, bounded-memory streaming quantile estimator that clusters data into adaptive centroids with extreme tail-accuracy for p99 and p99.9 metrics. |
| 2026-12-20 | [DBSCAN Density-Based Spatial Clusterer](projects/2026-12-20-dbscan-density-clusterer/) | A zero-dependency implementation of DBSCAN for discovering non-linear clusters and isolating noise in spatial data. |
| 2026-12-20 | [Cooley-Tukey FFT & Spectral Peak Analyzer](projects/2026-12-20-fft-spectral-analyzer/) | A pure Python implementation of the radix-2 Fast Fourier Transform (FFT) and inverse FFT for frequency domain decomposition and peak detection. |
| 2026-12-20 | [Canonical Huffman Compression & Entropy Codec](projects/2026-12-20-canonical-huffman-codec/) | A self-contained canonical Huffman encoder and decoder that packs variable-length prefix codes into byte-aligned bitstreams with Shannon entropy profiling. |
| 2026-12-20 | [Elastic Net Sparse Regressor (Coordinate Descent)](projects/2026-12-20-elastic-net-regressor/) | Implements cyclic coordinate descent with soft-thresholding for Elastic Net and Lasso linear models to achieve sparse feature selection from scratch. |
| 2026-12-20 | [AdaBoost Ensemble Classifier with Decision Stumps](projects/2026-12-20-adaboost-stump-ensemble/) | A pure-Python AdaBoost.M1 ensemble classifier using optimal decision stumps, feature importance attribution, and sample margin analysis. |
| 2026-12-20 | [Bradley-Terry Pairwise Preference Ranker](projects/2026-12-20-bradley-terry-ranker/) | Estimates latent item strength and win probabilities from pairwise comparison data using maximum likelihood via Minorization-Maximization. |
| 2026-12-22 | [Isotonic Probability Calibrator](projects/2026-12-22-isotonic-probability-calibrator/) | Calibrate overconfident classification probabilities using the Pool-Adjacent-Violators Algorithm with ECE tracking and ASCII reliability curves. |
| 2026-12-22 | [Conformal Prediction Intervals](projects/2026-12-22-conformal-prediction-intervals/) | Implements split conformal prediction with local variance scaling for distribution-free regression intervals with guaranteed finite-sample coverage. |
| 2026-12-23 | [Bayesian A/B/n Experiment Evaluator](projects/2026-12-23-bayesian-ab-testing-engine/) | Evaluates conversion rate experiments using Beta-Bernoulli conjugate posteriors, Monte Carlo risk evaluation, and credible interval stopping rules. |
| 2026-12-24 | [Causal Propensity Score Matcher](projects/2026-12-24-propensity-score-matcher/) | Estimates causal treatment effects from observational data using logistic propensity scores, caliper matching, and covariate balance diagnostics. |
| 2026-12-24 | [Autoregressive Beam Search Decoder with Length Normalization & N-Gram Blocking](projects/2026-12-24-beam-search-decoder/) | A clean autoregressive sequence decoding engine implementing beam search with length normalization and n-gram repetition blocking. |
| 2026-12-25 | [Kaplan-Meier Survival Analyzer with Log-Rank Hypothesis Test](projects/2026-12-25-kaplan-meier-survival-analyzer/) | Non-parametric survival analysis and cohort comparison implementing Kaplan-Meier estimation, Greenwood confidence intervals, and the two-sample log-rank test. |
| 2026-12-25 | [Pruned Exact Linear Time (PELT) Changepoint Detector](projects/2026-12-25-pelt-changepoint-detector/) | An exact multiple changepoint detection algorithm that finds optimal regime shifts in time-series data in linear time using dynamic programming with quadratic cost pruning. |
| 2026-12-25 | [Robust LOWESS (Locally Weighted Scatterplot Smoothing)](projects/2026-12-25-robust-lowess-smoother/) | An implementation of Cleveland's robust locally weighted regression (LOWESS) for non-parametric smoothing and outlier-resistant trend extraction. |
| 2026-12-25 | [Exact Shapley Value Model Explainer](projects/2026-12-25-exact-shapley-explainer/) | Computes exact Shapley feature attributions and waterfall explanations for arbitrary black-box predictive models using cooperative game theory. |
| 2026-12-25 | [K-Medoids Robust Clustering (PAM)](projects/2026-12-25-k-medoids-clusterer/) | Partitions multidimensional data around actual exemplar medoids using the Partitioning Around Medoids (PAM) algorithm with custom metrics and silhouette scoring. |
| 2026-12-25 | [Non-negative Matrix Factorization (NMF)](projects/2026-12-25-non-negative-matrix-factorizer/) | Decomposes non-negative data into interpretable basis and coefficient matrices using Lee-Seung multiplicative updates for unsupervised topic discovery. |
| 2026-12-25 | [RANSAC Robust Estimator](projects/2026-12-25-ransac-robust-estimator/) | A pure-Python implementation of the RANSAC algorithm for robust linear regression in the presence of severe outliers. |
| 2026-12-25 | [Sinkhorn Entropic Optimal Transport Solver](projects/2026-12-25-sinkhorn-optimal-transport/) | Computes Wasserstein distance and entropic optimal transport plans between probability distributions using the Sinkhorn-Knopp algorithm. |
| 2026-12-25 | [Affinity Propagation Clustering Engine](projects/2026-12-25-affinity-propagation-clustering/) | An exemplar-based clustering algorithm that discovers natural cluster centers through message passing without pre-specifying the number of clusters. |
| 2026-12-25 | [Bayesian Variable Elimination Engine](projects/2026-12-25-bayesian-variable-elimination/) | An exact probabilistic inference engine for discrete Bayesian networks implementing factor multiplication, marginalization, and evidence conditioning. |
| 2026-12-25 | [PrefixSpan Sequential Pattern Miner](projects/2026-12-25-prefixspan-sequence-miner/) | A sequential pattern mining engine using the PrefixSpan algorithm to discover frequent behavioral patterns and transition rules in event sequences. |
| 2026-12-25 | [Pareto Frontier & Non-Dominated Sorting Ranker](projects/2026-12-25-pareto-frontier-ranker/) | Computes Pareto-optimal fronts and crowding distances for multi-objective optimization and model selection. |
| 2026-12-26 | [FTRL-Proximal Online Sparse Linear Classifier](projects/2026-12-26-ftrl-proximal-regressor/) | An implementation of Google's Follow-The-Regularized-Leader (FTRL-Proximal) algorithm for streaming logistic regression with exact L1 sparsity and adaptive coordinate learning rates. |
| 2026-12-26 | [Gaussian Process Regressor with Exact Uncertainty Bounds](projects/2026-12-26-gaussian-process-regressor/) | A pure Python Gaussian Process regression engine with an RBF kernel, Cholesky-based posterior conditioning, and analytical log marginal likelihood estimation. |
| 2026-12-26 | [FM-Index Substring Search and Compressed Text Indexer](projects/2026-12-26-fm-index-search/) | Implements the Burrows-Wheeler Transform (BWT) and FM-Index with rank tables for O(\|P\|) exact pattern matching and text recovery without decompression. |
| 2026-12-26 | [Semi-Supervised Harmonic Label Propagator](projects/2026-12-26-harmonic-label-propagator/) | Propagates class labels across graph topologies using harmonic energy minimization and random-walk transitions to classify unannotated nodes from sparse seeds. |
| 2026-12-26 | [Louvain Modularity Community Detector](projects/2026-12-26-louvain-community-detector/) | Fast multi-level community detection on graphs via greedy modularity optimization and hierarchical network aggregation. |
| 2026-12-26 | [2D Iterative Closest Point (ICP) Rigid Registration Engine](projects/2026-12-26-icp-point-cloud-aligner/) | Aligns 2D point clouds using closed-form orthogonal Procrustes and nearest-neighbor correspondence without external dependencies. |
| 2026-12-26 | [Random Projection Forest (Approximate Nearest Neighbors)](projects/2026-12-26-random-projection-forest/) | An Approximate Nearest Neighbor (ANN) index using an ensemble of random projection trees to achieve fast sublinear vector search with high recall. |
| 2026-12-26 | [LinUCB Contextual Bandit Engine](projects/2026-12-26-linucb-contextual-bandit/) | An online contextual bandit implementation using disjoint LinUCB with Sherman-Morrison matrix updates for adaptive personalization. |
| 2026-12-26 | [Brandes Betweenness Centrality Analyzer](projects/2026-12-26-brandes-betweenness-centrality/) | Fast O(V*E) network centrality engine implementing Ulrik Brandes' algorithm alongside degree and closeness metrics to uncover critical brokers and hubs. |
| 2026-12-26 | [Bowyer-Watson Delaunay Triangulator](projects/2026-12-26-bowyer-watson-delaunay/) | An exact 2D Delaunay triangulation engine using the Bowyer-Watson incremental algorithm with dual Voronoi cell derivation. |
| 2026-12-28 | [Haar Wavelet Multi-Level Decomposition and Denoising](projects/2026-12-28-haar-wavelet-denoiser/) | Multi-level 1D Haar discrete wavelet transform with VisuShrink soft-thresholding for edge-preserving signal denoising. |
| 2026-12-28 | [Kohonen Self-Organizing Map (SOM)](projects/2026-12-28-kohonen-self-organizing-map/) | An unsupervised neural network that maps high-dimensional feature spaces onto a smooth 2D topological manifold with ANSI truecolor visualization. |
| 2026-12-28 | [Principal Component Analysis via Power Iteration & Deflation](projects/2026-12-28-pca-power-iteration/) | Computes principal components, explained variance ratios, and low-rank reconstructions using covariance power iteration and Hotelling's deflation in pure Python. |
| 2026-12-28 | [Navigable Small World (NSW) Approximate Nearest Neighbor Search](projects/2026-12-28-navigable-small-world-ann/) | High-dimensional vector indexing and approximate nearest neighbor search using Navigable Small World (NSW) proximity graphs. |
| 2026-12-29 | [Spectral Graph Bisection via Fiedler Vector](projects/2026-12-29-spectral-graph-bisection/) | Partitions graphs into optimal communities by computing the Laplacian Fiedler vector using shifted, deflated power iteration. |
| 2026-12-29 | [SimHash Near-Duplicate Detector with Multi-Index Lookup](projects/2026-12-29-simhash-near-duplicate-detector/) | Detects near-duplicate documents at scale using Charikar's 64-bit SimHash and multi-index table lookup for sublinear Hamming ball queries. |
| 2026-12-29 | [Fruchterman-Reingold Force-Directed Graph Layout Engine](projects/2026-12-29-force-directed-graph-layout/) | Calculates aesthetically balanced 2D graph embeddings using a physics-based spring-electrical model and renders them directly to an ASCII terminal canvas. |
| 2026-12-29 | [Differential Evolution Global Optimizer](projects/2026-12-29-differential-evolution-optimizer/) | A pure Python implementation of the Differential Evolution (DE/rand/1/bin) algorithm for global continuous optimization of non-convex, multimodal benchmark functions without gradients. |
| 2026-12-29 | [Personalized PageRank & Random Walk with Restart](projects/2026-12-29-personalized-pagerank-ranker/) | Computes topic-sensitive authority and personalized recommendations on directed graphs using Random Walk with Restart. |
| 2027-01-01 | [Gale-Shapley Stable Matching Engine](projects/2027-01-01-gale-shapley-matching/) | A many-to-one deferred acceptance matching engine with quotas and stability verification for two-sided market allocation. |
| 2027-01-01 | [Support Vector Machine with Simplified SMO Optimizer](projects/2027-01-01-smo-svm-classifier/) | Trains a soft-margin Support Vector Machine with linear and RBF kernels using Platt's Simplified Sequential Minimal Optimization algorithm. |
| 2027-01-01 | [Mean Shift Density Mode Clustering](projects/2027-01-01-mean-shift-clustering/) | A dependency-free Gaussian-kernel mean shift clustering engine with automatic mode discovery, cluster labeling, and silhouette evaluation. |
| 2027-01-01 | [Barnes-Hut N-Body Gravity Simulator](projects/2027-01-01-barnes-hut-nbody-simulator/) | An O(N log N) hierarchical quadtree simulator for 2D gravitational N-body dynamics with spatial multipole approximation. |
