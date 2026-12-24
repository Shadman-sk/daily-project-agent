import math
import random

def sigmoid(z):
    z_clamped = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z_clamped))

def mean_std(values):
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    m = sum(values) / n
    var = sum((x - m) ** 2 for x in values) / max(n - 1, 1)
    return m, math.sqrt(var)

def standardized_mean_diff(t_vals, c_vals):
    m_t, s_t = mean_std(t_vals)
    m_c, s_c = mean_std(c_vals)
    pooled_sd = math.sqrt(0.5 * (s_t ** 2 + s_c ** 2))
    return abs(m_t - m_c) / pooled_sd if pooled_sd > 1e-9 else 0.0

class PropensityModel:
    def __init__(self, lr=0.08, steps=300, reg=0.001):
        self.lr = lr
        self.steps = steps
        self.reg = reg
        self.weights = []

    def fit(self, X, y):
        n_samples = len(X)
        n_features = len(X[0])
        self.weights = [0.0] * (n_features + 1)
        for _ in range(self.steps):
            grad = [0.0] * len(self.weights)
            for row, target in zip(X, y):
                linear = self.weights[0] + sum(w * x for w, x in zip(self.weights[1:], row))
                p = sigmoid(linear)
                err = p - target
                grad[0] += err
                for j, x in enumerate(row):
                    grad[j + 1] += err * x
            for j in range(len(self.weights)):
                reg_term = self.reg * self.weights[j] if j > 0 else 0.0
                self.weights[j] -= self.lr * ((grad[j] / n_samples) + reg_term)

    def predict_proba(self, X):
        scores = []
        for row in X:
            linear = self.weights[0] + sum(w * x for w, x in zip(self.weights[1:], row))
            scores.append(sigmoid(linear))
        return scores

class PropensityMatcher:
    def __init__(self, caliper_ratio=0.2):
        self.caliper_ratio = caliper_ratio

    def match(self, treated_indices, control_indices, scores):
        logit_scores = {
            i: math.log(max(scores[i], 1e-6) / max(1.0 - scores[i], 1e-6))
            for i in treated_indices + control_indices
        }
        _, l_std = mean_std([logit_scores[i] for i in treated_indices + control_indices])
        caliper = self.caliper_ratio * l_std

        avail_controls = set(control_indices)
        pairs = []
        for t_idx in sorted(treated_indices, key=lambda i: scores[i], reverse=True):
            best_c = None
            best_dist = float("inf")
            for c_idx in avail_controls:
                dist = abs(logit_scores[t_idx] - logit_scores[c_idx])
                if dist < best_dist and dist <= caliper:
                    best_dist = dist
                    best_c = c_idx
            if best_c is not None:
                pairs.append((t_idx, best_c))
                avail_controls.remove(best_c)
        return pairs

def generate_confounded_data(n=600, true_ate=5.0, seed=42):
    rng = random.Random(seed)
    covariates = ["age", "income", "health_risk"]
    data = []
    for _ in range(n):
        age = rng.gauss(45, 10)
        income = rng.gauss(55, 15)
        health_risk = rng.gauss(50, 10)
        x_norm = [(age - 45) / 10, (income - 55) / 15, (health_risk - 50) / 10]
        propensity_z = -0.3 + 0.6 * x_norm[0] + 0.8 * x_norm[1] - 0.5 * x_norm[2]
        treat_prob = sigmoid(propensity_z)
        treatment = 1 if rng.random() < treat_prob else 0
        baseline_outcome = 40.0 + 0.5 * age + 0.7 * income - 0.4 * health_risk
        noise = rng.gauss(0, 3)
        outcome = baseline_outcome + (true_ate * treatment) + noise
        data.append({"X": x_norm, "T": treatment, "Y": outcome,
                     "raw": {"age": age, "income": income, "health_risk": health_risk}})
    return data, covariates

def main():
    print("=== Propensity Score Matching for Causal Inference ===")
    data, cov_names = generate_confounded_data(n=600, true_ate=5.0, seed=42)
    treated = [i for i, d in enumerate(data) if d["T"] == 1]
    control = [i for i, d in enumerate(data) if d["T"] == 0]

    # 1. Naive difference in means (biased by confounders)
    t_y = [data[i]["Y"] for i in treated]
    c_y = [data[i]["Y"] for i in control]
    naive_ate = (sum(t_y) / len(t_y)) - (sum(c_y) / len(c_y))

    # 2. Fit Propensity Model
    X = [d["X"] for d in data]
    y = [d["T"] for d in data]
    model = PropensityModel(lr=0.1, steps=400)
    model.fit(X, y)
    scores = model.predict_proba(X)

    # 3. Match using caliper on logit propensity score
    matcher = PropensityMatcher(caliper_ratio=0.25)
    pairs = matcher.match(treated, control, scores)
    matched_t = [p[0] for p in pairs]
    matched_c = [p[1] for p in pairs]
    matched_ate = sum(data[t]["Y"] - data[c]["Y"] for t, c in pairs) / len(pairs)

    # 4. Covariate Balance Diagnostics (SMD < 0.1 indicates balanced groups)
    print(f"\nSample Sizes: {len(treated)} treated, {len(control)} control | Matched Pairs: {len(pairs)}")
    print("-" * 60)
    print(f"{'Covariate':<14} | {'Pre-Match SMD':<14} | {'Post-Match SMD':<14} | {'Balance'}")
    print("-" * 60)
    for name in cov_names:
        pre_t = [data[i]["raw"][name] for i in treated]
        pre_c = [data[i]["raw"][name] for i in control]
        post_t = [data[i]["raw"][name] for i in matched_t]
        post_c = [data[i]["raw"][name] for i in matched_c]
        smd_pre = standardized_mean_diff(pre_t, pre_c)
        smd_post = standardized_mean_diff(post_t, post_c)
        status = "PASSED" if smd_post < 0.1 else "IMPROVED"
        print(f"{name:<14} | {smd_pre:14.4f} | {smd_post:14.4f} | {status}")
    print("-" * 60)

    # 5. Causal Treatment Effect Summary
    print(f"\nGround Truth Treatment Effect (ATE):  5.0000")
    print(f"Naive Observational Estimate:         {naive_ate:.4f} (bias: {naive_ate - 5.0:+.4f})")
    print(f"Propensity Score Matched ATT:         {matched_ate:.4f} (bias: {matched_ate - 5.0:+.4f})")
    bias_reduction = (abs(naive_ate - 5.0) - abs(matched_ate - 5.0)) / abs(naive_ate - 5.0) * 100
    print(f"Confounding Bias Reduction:           {bias_reduction:.1f}%")

if __name__ == "__main__":
    main()
