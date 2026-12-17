import math
from collections import defaultdict
from typing import List, Tuple


class ViterbiTagger:
    """First-order Hidden Markov Model sequence tagger using Viterbi decoding."""

    def __init__(self, smoothing: float = 1e-3):
        self.smoothing = smoothing
        self.tags = set()
        self.vocab = set()
        self.start_log_p = {}
        self.trans_log_p = defaultdict(dict)
        self.emit_log_p = defaultdict(dict)
        self.default_emit_log_p = defaultdict(float)

    def fit(self, corpus: List[List[Tuple[str, str]]]):
        """Train transition and emission probabilities from tagged sentences."""
        start_counts = defaultdict(int)
        trans_counts = defaultdict(lambda: defaultdict(int))
        emit_counts = defaultdict(lambda: defaultdict(int))
        tag_counts = defaultdict(int)

        for sentence in corpus:
            if not sentence:
                continue
            first_word, first_tag = sentence[0]
            start_counts[first_tag] += 1

            for i, (word, tag) in enumerate(sentence):
                w_lower = word.lower()
                self.tags.add(tag)
                self.vocab.add(w_lower)
                tag_counts[tag] += 1
                emit_counts[tag][w_lower] += 1

                if i > 0:
                    prev_tag = sentence[i - 1][1]
                    trans_counts[prev_tag][tag] += 1

        num_sentences = len(corpus)
        num_tags = len(self.tags)
        vocab_size = len(self.vocab)

        # Compute start log-probabilities with add-k smoothing
        for tag in self.tags:
            count = start_counts[tag] + self.smoothing
            denom = num_sentences + self.smoothing * num_tags
            self.start_log_p[tag] = math.log(count / denom)

        # Compute transition log-probabilities with add-k smoothing
        for t1 in self.tags:
            t1_total = sum(trans_counts[t1].values()) + self.smoothing * num_tags
            for t2 in self.tags:
                count = trans_counts[t1][t2] + self.smoothing
                self.trans_log_p[t1][t2] = math.log(count / t1_total)

        # Compute emission log-probabilities with add-k smoothing
        for tag in self.tags:
            denom = tag_counts[tag] + self.smoothing * (vocab_size + 1)
            for word in self.vocab:
                count = emit_counts[tag][word] + self.smoothing
                self.emit_log_p[tag][word] = math.log(count / denom)
            # Unknown word emission fallback
            self.default_emit_log_p[tag] = math.log(self.smoothing / denom)

    def predict(self, tokens: List[str]) -> List[str]:
        """Find the most likely sequence of hidden states via Viterbi decoding."""
        if not tokens:
            return []

        tokens = [t.lower() for t in tokens]
        trellis = [{}]
        backpointers = [{}]

        # Initialization step (t = 0)
        first_tok = tokens[0]
        for tag in self.tags:
            emit_p = self.emit_log_p[tag].get(first_tok, self.default_emit_log_p[tag])
            trellis[0][tag] = self.start_log_p[tag] + emit_p
            backpointers[0][tag] = None

        # Recursion step (t = 1 .. T-1)
        for t in range(1, len(tokens)):
            trellis.append({})
            backpointers.append({})
            token = tokens[t]

            for curr_tag in self.tags:
                emit_p = self.emit_log_p[curr_tag].get(token, self.default_emit_log_p[curr_tag])
                best_prev_tag = None
                best_score = float("-inf")

                for prev_tag in self.tags:
                    score = trellis[t - 1][prev_tag] + self.trans_log_p[prev_tag][curr_tag]
                    if score > best_score:
                        best_score = score
                        best_prev_tag = prev_tag

                trellis[t][curr_tag] = best_score + emit_p
                backpointers[t][curr_tag] = best_prev_tag

        # Termination step: find maximum final state
        last_t = len(tokens) - 1
        best_last_tag = max(trellis[last_t], key=trellis[last_t].get)

        # Path backtracking
        path = [best_last_tag]
        for t in range(last_t, 0, -1):
            best_last_tag = backpointers[t][best_last_tag]
            path.append(best_last_tag)

        path.reverse()
        return path


def demo():
    training_data = [
        [("The", "DET"), ("dog", "NOUN"), ("barks", "VERB"), ("loudly", "ADV")],
        [("A", "DET"), ("fast", "ADJ"), ("car", "NOUN"), ("drives", "VERB"), ("by", "ADP")],
        [("She", "PRON"), ("reads", "VERB"), ("a", "DET"), ("long", "ADJ"), ("book", "NOUN")],
        [("Time", "NOUN"), ("flies", "VERB"), ("like", "ADP"), ("an", "DET"), ("arrow", "NOUN")],
        [("Fruit", "NOUN"), ("flies", "NOUN"), ("like", "VERB"), ("a", "DET"), ("banana", "NOUN")],
        [("He", "PRON"), ("can", "VERB"), ("book", "VERB"), ("a", "DET"), ("flight", "NOUN")],
        [("They", "PRON"), ("run", "VERB"), ("fast", "ADV")],
        [("The", "DET"), ("run", "NOUN"), ("was", "VERB"), ("tiring", "ADJ")],
    ]

    tagger = ViterbiTagger(smoothing=0.01)
    tagger.fit(training_data)

    test_cases = [
        "Time flies like an arrow",
        "Fruit flies like a banana",
        "They book a fast car",
        "She will run fast",  # 'will' is out-of-vocabulary
    ]

    print("=" * 60)
    print("       Viterbi HMM Part-of-Speech Tagger Demo")
    print("=" * 60)
    for sentence in test_cases:
        words = sentence.split()
        tags = tagger.predict(words)
        pairs = [f"{w}/{t}" for w, t in zip(words, tags)]
        print(f"\nInput : {sentence}")
        print(f"Tagged: {' '.join(pairs)}")
    print("=" * 60)


if __name__ == "__main__":
    demo()
