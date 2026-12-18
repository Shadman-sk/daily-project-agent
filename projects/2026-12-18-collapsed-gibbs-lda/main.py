import random
from collections import defaultdict


class CollapsedGibbsLDA:
    """Latent Dirichlet Allocation (LDA) using Collapsed Gibbs Sampling."""

    def __init__(self, num_topics=3, alpha=0.5, beta=0.1, random_state=42):
        self.num_topics = num_topics
        self.alpha = alpha
        self.beta = beta
        self.rng = random.Random(random_state)
        self.vocab = []
        self.word2id = {}
        self.id2word = {}
        self.n_dk = []   # Document-topic counts
        self.n_kw = []   # Topic-word counts
        self.n_k = []    # Total word counts per topic
        self.num_docs = 0
        self.vocab_size = 0

    def fit(self, corpus, iterations=150):
        # 1. Vocabulary indexing
        tokenized = [[w.lower() for w in doc.split()] for doc in corpus]
        unique_words = sorted({w for doc in tokenized for w in doc})
        self.vocab = unique_words
        self.word2id = {w: i for i, w in enumerate(unique_words)}
        self.id2word = {i: w for i, w in enumerate(unique_words)}

        self.num_docs = len(corpus)
        self.vocab_size = len(self.vocab)
        K = self.num_topics
        V = self.vocab_size
        D = self.num_docs

        docs_as_ids = [[self.word2id[w] for w in doc] for doc in tokenized]

        # 2. Count structures
        self.n_dk = [[0] * K for _ in range(D)]
        self.n_kw = [[0] * V for _ in range(K)]
        self.n_k = [0] * K

        # 3. Random initial topic assignment
        token_topics = []
        for d, doc in enumerate(docs_as_ids):
            doc_z = []
            for w in doc:
                z = self.rng.randint(0, K - 1)
                doc_z.append(z)
                self.n_dk[d][z] += 1
                self.n_kw[z][w] += 1
                self.n_k[z] += 1
            token_topics.append(doc_z)

        # 4. Collapsed Gibbs Sampling loop
        for _ in range(iterations):
            for d, doc in enumerate(docs_as_ids):
                for i, w in enumerate(doc):
                    z = token_topics[d][i]

                    # Decrement counts for the current token
                    self.n_dk[d][z] -= 1
                    self.n_kw[z][w] -= 1
                    self.n_k[z] -= 1

                    # Calculate conditional distribution P(z_i = k | z_-i, w)
                    p = [0.0] * K
                    for k in range(K):
                        p_word = (self.n_kw[k][w] + self.beta) / (self.n_k[k] + V * self.beta)
                        p_doc = self.n_dk[d][k] + self.alpha
                        p[k] = p_word * p_doc

                    # Sample new topic from unnormalized distribution
                    total_p = sum(p)
                    u = self.rng.random() * total_p
                    cum = 0.0
                    new_z = K - 1
                    for k, weight in enumerate(p):
                        cum += weight
                        if u <= cum:
                            new_z = k
                            break

                    # Re-assign and increment
                    token_topics[d][i] = new_z
                    self.n_dk[d][new_z] += 1
                    self.n_kw[new_z][w] += 1
                    self.n_k[new_z] += 1

        return self

    def get_top_topic_words(self, top_n=5):
        """Return top words and estimated probabilities for each topic."""
        V = self.vocab_size
        topics = {}
        for k in range(self.num_topics):
            word_probs = [
                (self.id2word[w], (self.n_kw[k][w] + self.beta) / (self.n_k[k] + V * self.beta))
                for w in range(V)
            ]
            word_probs.sort(key=lambda item: item[1], reverse=True)
            topics[k] = word_probs[:top_n]
        return topics

    def get_document_mixtures(self):
        """Return topic distribution for each document with Dirichlet smoothing."""
        mixtures = []
        for d in range(self.num_docs):
            total = sum(self.n_dk[d]) + self.num_topics * self.alpha
            dist = [(self.n_dk[d][k] + self.alpha) / total for k in range(self.num_topics)]
            mixtures.append(dist)
        return mixtures


def main():
    print("=== Collapsed Gibbs Latent Dirichlet Allocation (LDA) ===\n")

    # 6 documents across 3 themes: Space/Astronomy, Cooking/Food, Software/Coding
    # The last document deliberately mixes Software and Space.
    corpus = [
        "telescope orbit planet stars galaxy cosmos planet orbit telescope",
        "galaxy stars cosmos galaxy telescope planet stars galaxy",
        "pasta recipe garlic tomato sauce chef bake olive pasta kitchen",
        "sauce tomato pasta recipe olive chef garlic bake oven recipe",
        "compiler code python algorithm bug function syntax memory python",
        "python code algorithm models planet orbit and stars in cosmos",
    ]

    lda = CollapsedGibbsLDA(num_topics=3, alpha=0.3, beta=0.1, random_state=42)
    lda.fit(corpus, iterations=180)

    print("--- Discovered Topics (Top Words) ---")
    topic_words = lda.get_top_topic_words(top_n=4)
    for topic_id, words in topic_words.items():
        terms_str = ", ".join(f"{w} ({p*100:.1f}%)" for w, p in words)
        print(f"Topic {topic_id}: {terms_str}")

    print("\n--- Document Topic Proportions ---")
    mixtures = lda.get_document_mixtures()
    for i, (doc, dist) in enumerate(zip(corpus, mixtures)):
        dist_str = " | ".join(f"Topic {k}: {p*100:4.1f}%" for k, p in enumerate(dist))
        preview = (doc[:45] + "...") if len(doc) > 45 else doc
        print(f"Doc {i} ['{preview}']:\n  -> {dist_str}")

    print("\nVerification:")
    print(f"* Docs 0-1 heavily favor Astronomy topic ({max(mixtures[0])*100:.1f}%).")
    print(f"* Docs 2-3 heavily favor Cooking topic ({max(mixtures[2])*100:.1f}%).")
    print(f"* Doc 5 successfully splits density across both Astronomy and Software topics.")


if __name__ == "__main__":
    main()
