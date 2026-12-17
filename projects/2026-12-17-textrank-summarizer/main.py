import math
import re
from collections import defaultdict

# Minimal English stop words list for keyword and sentence similarity filtering
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most",
    "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she",
    "should", "so", "some", "such", "t", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "with", "you", "your", "yours",
}

def tokenize_words(text: str) -> list[str]:
    """Extract lowercase alpha-numeric tokens from text."""
    return re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())

def split_sentences(text: str) -> list[str]:
    """Split raw text into clean, non-empty sentences."""
    raw_sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip().replace("\n", " ") for s in raw_sentences if s.strip()]

def sentence_similarity(s1_tokens: list[str], s2_tokens: list[str]) -> float:
    """Calculate Mihalcea-Tarau overlap similarity normalized by log-lengths."""
    words1 = set(s1_tokens) - STOP_WORDS
    words2 = set(s2_tokens) - STOP_WORDS
    if not words1 or not words2:
        return 0.0
    shared = words1.intersection(words2)
    if not shared:
        return 0.0
    norm = math.log(len(words1) + 1) + math.log(len(words2) + 1)
    return len(shared) / norm if norm > 0 else 0.0

def pagerank(nodes: list, edges: dict[tuple, float], damping: float = 0.85, max_iter: int = 50, tol: float = 1e-4) -> dict:
    """Compute standard weighted PageRank scores over a graph."""
    n = len(nodes)
    if n == 0:
        return {}
    scores = {node: 1.0 / n for node in nodes}
    out_weight_sum = defaultdict(float)
    neighbors = defaultdict(list)
    for (u, v), w in edges.items():
        out_weight_sum[u] += w
        neighbors[v].append((u, w))

    for _ in range(max_iter):
        new_scores = {}
        diff = 0.0
        for node in nodes:
            rank_sum = sum(scores[nbr] * (weight / out_weight_sum[nbr]) for nbr, weight in neighbors[node] if out_weight_sum[nbr] > 0)
            new_scores[node] = (1.0 - damping) + damping * rank_sum
            diff += abs(new_scores[node] - scores[node])
        scores = new_scores
        if diff < tol:
            break
    return scores

def summarize(text: str, top_n: int = 3) -> list[tuple[int, str, float]]:
    """Extract top_n salient sentences, returned in their original discourse order."""
    sentences = split_sentences(text)
    if len(sentences) <= top_n:
        return [(i, s, 1.0) for i, s in enumerate(sentences)]

    tokenized = [tokenize_words(s) for s in sentences]
    edges = {}
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            sim = sentence_similarity(tokenized[i], tokenized[j])
            if sim > 0:
                edges[(i, j)] = sim
                edges[(j, i)] = sim

    scores = pagerank(list(range(len(sentences))), edges)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    ranked_by_pos = sorted(ranked, key=lambda x: x[0])
    return [(idx, sentences[idx], scores[idx]) for idx, _ in ranked_by_pos]

def extract_keywords(text: str, top_k: int = 5, window_size: int = 3) -> list[tuple[str, float]]:
    """Extract key terms using word co-occurrence graph PageRank."""
    words = [w for w in tokenize_words(text) if w not in STOP_WORDS]
    unique_words = list(set(words))
    edges = defaultdict(float)

    for i, w1 in enumerate(words):
        for j in range(i + 1, min(i + window_size, len(words))):
            w2 = words[j]
            if w1 != w2:
                edges[(w1, w2)] += 1.0
                edges[(w2, w1)] += 1.0

    scores = pagerank(unique_words, dict(edges))
    sorted_kw = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_kw[:top_k]

if __name__ == "__main__":
    sample_text = (
        "NASA's Perseverance rover landed on Mars in February 2021 with an ambitious scientific mandate. "
        "The primary objective is to seek signs of ancient microbial life and collect rock core samples. "
        "Equipped with sophisticated spectrometers and cameras, the rover investigates the geology of Jezero Crater. "
        "Scientists believe Jezero was once flooded with water and home to an ancient river delta system. "
        "In addition to astrobiology, Perseverance tests technologies essential for future human exploration of Mars. "
        "One landmark experiment is MOXIE, which successfully produced breathable oxygen directly from atmospheric carbon dioxide. "
        "The collected core samples are carefully sealed inside sterile titanium tubes for eventual retrieval by a return mission. "
        "Future missions planned by NASA and the European Space Agency aim to return these precious samples safely to Earth."
    )

    print("=" * 60)
    print("ORIGINAL TEXT (8 sentences, Jezero Crater mission)")
    print("=" * 60)
    for i, s in enumerate(split_sentences(sample_text), 1):
        print(f"[{i}] {s}")

    print("\n" + "=" * 60)
    print("TEXTRANK EXTRACTIVE SUMMARY (Top 3 Sentences in Flow Order)")
    print("=" * 60)
    summary = summarize(sample_text, top_n=3)
    for orig_idx, sentence, score in summary:
        print(f"* [Sentence #{orig_idx + 1}] (Score: {score:.4f})")
        print(f"  \"{sentence}\"")

    print("\n" + "=" * 60)
    print("TOP 6 EXTRACTED KEYWORDS (Co-occurrence Window = 3)")
    print("=" * 60)
    keywords = extract_keywords(sample_text, top_k=6)
    for rank, (word, score) in enumerate(keywords, 1):
        print(f"{rank}. {word:<15} (PageRank: {score:.4f})")
