import math
import re
from collections import Counter, defaultdict


def tokenize(text):
    """Extract lowercase alphabetic words of length >= 2."""
    return re.findall(r"\b[a-z]{2,}\b", text.lower())


class ExplainableNaiveBayes:
    """Binary Naive Bayes text classifier with log-odds token attribution."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = []
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.total_words = defaultdict(int)
        self.vocab = set()

    def fit(self, docs, labels):
        self.classes = sorted(list(set(labels)))
        if len(self.classes) != 2:
            raise ValueError("Classifier is configured for binary classification.")

        for doc, label in zip(docs, labels):
            self.class_counts[label] += 1
            tokens = tokenize(doc)
            for token in tokens:
                self.word_counts[label][token] += 1
                self.total_words[label] += 1
                self.vocab.add(token)
        return self

    def _word_log_likelihood(self, word, label):
        """Log likelihood with Laplace (add-alpha) smoothing."""
        count = self.word_counts[label].get(word, 0)
        denom = self.total_words[label] + self.alpha * (len(self.vocab) + 1)
        return math.log((count + self.alpha) / denom)

    def predict_explain(self, text):
        tokens = tokenize(text)
        c0, c1 = self.classes
        total_docs = sum(self.class_counts.values())

        prior0 = math.log(self.class_counts[c0] / total_docs)
        prior1 = math.log(self.class_counts[c1] / total_docs)
        base_log_odds = prior1 - prior0

        attributions = []
        for word in tokens:
            ll0 = self._word_log_likelihood(word, c0)
            ll1 = self._word_log_likelihood(word, c1)
            contribution = ll1 - ll0
            attributions.append((word, contribution))

        total_log_odds = base_log_odds + sum(c for _, c in attributions)
        p_c1 = 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, total_log_odds))))
        p_c0 = 1.0 - p_c1

        predicted = c1 if total_log_odds >= 0 else c0
        confidence = p_c1 if predicted == c1 else p_c0

        # Sort tokens by absolute impact
        attributions.sort(key=lambda item: abs(item[1]), reverse=True)

        return {
            "predicted": predicted,
            "confidence": confidence,
            "base_log_odds": base_log_odds,
            "total_log_odds": total_log_odds,
            "probabilities": {c0: p_c0, c1: p_c1},
            "attributions": attributions,
        }


def demo():
    train_docs = [
        ("Billing error: need refund for duplicate charge on my credit card", "billing"),
        ("Invoice payment failed, receipt shows incorrect subscription fee", "billing"),
        ("Cancel subscription and reimburse my account balance immediately", "billing"),
        ("Overdue charge on account, please send updated invoice payment receipt", "billing"),
        ("Credit card was charged twice for annual pricing plan", "billing"),
        ("Server crash with memory leak after docker deploy timeout", "technical"),
        ("Bug in API endpoint returning 500 internal server error", "technical"),
        ("Database latency spike causing connection timeout in cluster", "technical"),
        ("Stack trace exception during application startup deploy crash", "technical"),
        ("High memory usage and kernel panic in backend worker process", "technical"),
    ]

    docs = [d[0] for d in train_docs]
    labels = [d[1] for d in train_docs]

    clf = ExplainableNaiveBayes(alpha=1.0).fit(docs, labels)
    c0, c1 = clf.classes

    test_samples = [
        "Subscription invoice was paid but API deploy server is throwing crash error",
        "Refund request: the database charged my credit card twice after cluster timeout",
        "Payment declined on renewal due to network connection timeout exception",
    ]

    print("=" * 72)
    print(" EXPLAINABLE NAIVE BAYES CLASSIFIER")
    print(f" Trained on {len(docs)} documents across classes: {c0} vs {c1}")
    print(f" Vocabulary size: {len(clf.vocab)} unique terms")
    print("=" * 72)

    for i, sample in enumerate(test_samples, 1):
        res = clf.predict_explain(sample)
        print(f"\n[Test Case {i}]")
        print(f'Text: "{sample}"')
        print(f"Prediction: {res['predicted'].upper()} (Confidence: {res['confidence'] * 100:.2f}%)")
        print(f"P({c0}) = {res['probabilities'][c0]:.3f} | P({c1}) = {res['probabilities'][c1]:.3f}")
        print("Top Token Evidence (Log-Likelihood Ratio toward technical [+]/billing [-]):")

        for word, weight in res["attributions"][:5]:
            bar_len = min(20, int(abs(weight) * 6))
            direction = f"-> {c1}" if weight > 0 else f"-> {c0}"
            bar = "#" * bar_len
            print(f"  {word:<14} {weight:+6.2f}  |{bar:<20}| {direction}")
    print("\n" + "=" * 72)


if __name__ == "__main__":
    demo()
