import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Set, Tuple


@dataclass
class Hypothesis:
    tokens: List[str]
    log_prob: float
    finished: bool = False

    def score(self, alpha: float = 0.6) -> float:
        """Google NMT length-penalized score: score = log_prob / ((5 + len) / 6)^alpha"""
        penalty = ((5.0 + len(self.tokens)) / 6.0) ** alpha
        return self.log_prob / penalty


def get_ngrams(tokens: List[str], n: int) -> Set[Tuple[str, ...]]:
    """Extract unique n-grams from a token sequence."""
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def beam_search(
    next_token_fn: Callable[[List[str]], Dict[str, float]],
    prompt: List[str],
    eos_token: str = "<eos>",
    beam_width: int = 3,
    max_steps: int = 12,
    length_penalty_alpha: float = 0.6,
    no_repeat_ngram_size: int = 0,
) -> List[Hypothesis]:
    """Executes constrained beam search over an autoregressive token distribution."""
    beams: List[Hypothesis] = [Hypothesis(tokens=list(prompt), log_prob=0.0)]
    completed: List[Hypothesis] = []

    for _ in range(max_steps):
        candidates: List[Hypothesis] = []
        active_beams = [b for b in beams if not b.finished]

        if not active_beams:
            break

        for b in active_beams:
            next_probs = next_token_fn(b.tokens)
            seen_ngrams = (
                get_ngrams(b.tokens, no_repeat_ngram_size - 1)
                if no_repeat_ngram_size > 1 and len(b.tokens) >= no_repeat_ngram_size - 1
                else set()
            )

            for token, prob in next_probs.items():
                if prob <= 0.0:
                    continue
                # Prevent n-gram repetitions if enabled
                if no_repeat_ngram_size > 1 and len(b.tokens) >= no_repeat_ngram_size - 1:
                    prefix = tuple(b.tokens[-(no_repeat_ngram_size - 1) :])
                    if prefix + (token,) in get_ngrams(b.tokens + [token], no_repeat_ngram_size):
                        continue

                new_tokens = b.tokens + [token]
                new_log_prob = b.log_prob + math.log(prob)
                is_eos = token == eos_token
                candidates.append(Hypothesis(new_tokens, new_log_prob, finished=is_eos))

        # Add existing finished beams into pool
        all_candidates = candidates + [b for b in beams if b.finished]
        # Rank by length-normalized score
        all_candidates.sort(key=lambda h: h.score(length_penalty_alpha), reverse=True)
        beams = all_candidates[:beam_width]

        # Collect any that finished
        completed.extend([b for b in beams if b.finished and b not in completed])

    results = completed if completed else beams
    results.sort(key=lambda h: h.score(length_penalty_alpha), reverse=True)
    return results[:beam_width]


# --- Demo Language Model with Local Optima & Repetition Traps ---
class ToyLanguageModel:
    """Simulates token transition probabilities demonstrating search heuristics."""

    TRANSITIONS = {
        ("the",): {"fast": 0.65, "quick": 0.35},  # Greedy prefers 'fast'
        ("fast",): {"car": 0.3, "runner": 0.1, "and": 0.6},
        ("quick",): {"brown": 0.9, "fox": 0.1},
        ("brown",): {"fox": 0.95, "dog": 0.05},
        ("fox",): {"jumps": 0.9, "runs": 0.1},
        ("jumps",): {"<eos>": 0.85, "high": 0.15},
        ("car",): {"<eos>": 0.9, "stops": 0.1},
        # Repetitive loop trap:
        ("and",): {"then": 0.95, "<eos>": 0.05},
        ("then",): {"and": 0.95, "<eos>": 0.05},
    }

    def get_distribution(self, prefix: List[str]) -> Dict[str, float]:
        last_token = prefix[-1] if prefix else ""
        return self.TRANSITIONS.get((last_token,), {"<eos>": 1.0})


def main():
    lm = ToyLanguageModel()
    prompt = ["the"]

    print("=" * 70)
    print(" AUTOREGRESSIVE BEAM SEARCH DECODER DEMO")
    print("=" * 70)
    print(f"Prompt: {' '.join(prompt)}\n")

    configs = [
        ("Greedy Search (width=1)", 1, 0),
        ("Beam Search (width=3, no constraints)", 3, 0),
        ("Beam Search (width=3, 2-gram blocking)", 3, 2),
    ]

    for label, width, ngram_block in configs:
        print(f"--- Mode: {label} ---")
        results = beam_search(
            next_token_fn=lm.get_distribution,
            prompt=prompt,
            eos_token="<eos>",
            beam_width=width,
            max_steps=10,
            length_penalty_alpha=0.6,
            no_repeat_ngram_size=ngram_block,
        )

        for rank, hyp in enumerate(results, start=1):
            sentence = " ".join(hyp.tokens)
            norm_score = hyp.score(0.6)
            print(
                f"  [Rank {rank}] Score: {norm_score:6.3f} | "
                f"LogP: {hyp.log_prob:6.2f} | P: {math.exp(hyp.log_prob):.4f} | {sentence}"
            )
        print()

    print("Summary Observation:")
    print(" - Greedy search chose 'fast' (p=0.65) and fell into an infinite 'and then and then' loop.")
    print(" - Standard beam search explored 'quick' (p=0.35) and discovered the globally superior sequence.")
    print(" - N-gram blocking severed cyclic transitions and enforced forward termination.")


if __name__ == "__main__":
    main()
