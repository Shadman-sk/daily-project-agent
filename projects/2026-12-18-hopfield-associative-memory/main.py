import random
from typing import List, Tuple


class HopfieldNetwork:
    """Discrete Hopfield Network using Hebbian learning and bipolar states ({-1, +1})."""

    def __init__(self, size: int):
        self.size = size
        # Initialize weight matrix (size x size) to 0.0
        self.weights = [[0.0] * size for _ in range(size)]

    def train(self, patterns: List[List[int]]) -> None:
        """Train the network on bipolar patterns using the Hebbian learning rule."""
        num_patterns = len(patterns)
        for i in range(self.size):
            for j in range(self.size):
                if i == j:
                    self.weights[i][j] = 0.0
                else:
                    corr = sum(p[i] * p[j] for p in patterns)
                    self.weights[i][j] = corr / num_patterns

    def energy(self, state: List[int]) -> float:
        """Calculate the Lyapunov energy of a network state: E = -0.5 * s^T * W * s."""
        e = 0.0
        for i in range(self.size):
            for j in range(self.size):
                e += self.weights[i][j] * state[i] * state[j]
        return -0.5 * e

    def recall(
        self, query: List[int], max_iters: int = 20, seed: int = 42
    ) -> Tuple[List[int], List[float], int]:
        """Asynchronously updates nodes in random order until convergence to an energy minimum."""
        rng = random.Random(seed)
        state = list(query)
        energy_history = [self.energy(state)]

        for step in range(1, max_iters + 1):
            indices = list(range(self.size))
            rng.shuffle(indices)
            changed = False

            for i in indices:
                h = sum(self.weights[i][j] * state[j] for j in range(self.size))
                new_val = 1 if h >= 0 else -1
                if new_val != state[i]:
                    state[i] = new_val
                    changed = True

            energy_history.append(self.energy(state))
            if not changed:
                return state, energy_history, step

        return state, energy_history, max_iters


def pattern_from_ascii(art: str) -> List[int]:
    """Converts a multiline ASCII grid ('#' -> 1, '.' -> -1) into a bipolar vector."""
    vector = []
    for char in art.replace("\n", "").replace(" ", ""):
        if char == "#":
            vector.append(1)
        elif char == ".":
            vector.append(-1)
    return vector


def render_ascii(vector: List[int], width: int, height: int) -> str:
    """Renders a bipolar vector back into a 2D ASCII grid."""
    lines = []
    for r in range(height):
        row = vector[r * width : (r + 1) * width]
        lines.append(" ".join("#" if v == 1 else "." for v in row))
    return "\n".join(lines)


def add_noise(vector: List[int], flip_prob: float, seed: int = 7) -> List[int]:
    """Flips random bits with probability `flip_prob`."""
    rng = random.Random(seed)
    noisy = list(vector)
    for i in range(len(noisy)):
        if rng.random() < flip_prob:
            noisy[i] *= -1
    return noisy


def main():
    width, height = 7, 7
    size = width * height

    # Define three 7x7 prototype letter patterns
    raw_patterns = {
        "T": (
            "#######"
            "..###.."
            "...#..."
            "...#..."
            "...#..."
            "...#..."
            "...#..."
        ),
        "O": (
            ".#####."
            "##...##"
            "##...##"
            "##...##"
            "##...##"
            "##...##"
            ".#####."
        ),
        "X": (
            "##...##"
            ".##.##."
            "..###.."
            "...#..."
            "..###.."
            ".##.##."
            "##...##"
        ),
    }

    patterns = {name: pattern_from_ascii(art) for name, art in raw_patterns.items()}

    print("=" * 60)
    print("Hopfield Network Associative Memory Demo (7x7 Bipolar Grid)")
    print("=" * 60)

    # 1. Initialize and train network
    net = HopfieldNetwork(size=size)
    net.train(list(patterns.values()))
    print(f"Trained on {len(patterns)} patterns: {list(patterns.keys())}\n")

    # 2. Corrupt one pattern with 30% noise
    target_name = "X"
    original = patterns[target_name]
    noise_level = 0.30
    corrupted = add_noise(original, flip_prob=noise_level, seed=42)
    flips = sum(1 for a, b in zip(original, corrupted) if a != b)

    # 3. Perform associative recall
    recovered, energies, iters = net.recall(corrupted, max_iters=20, seed=123)
    correct_bits = sum(1 for a, b in zip(original, recovered) if a == b)
    accuracy = (correct_bits / size) * 100.0

    # 4. Display visual comparison
    orig_lines = render_ascii(original, width, height).split("\n")
    corr_lines = render_ascii(corrupted, width, height).split("\n")
    reco_lines = render_ascii(recovered, width, height).split("\n")

    print(f"Target Pattern: '{target_name}'  |  Corrupted ({flips}/{size} bits flipped)  |  Recovered Memory")
    print("-" * 70)
    for o, c, r in zip(orig_lines, corr_lines, reco_lines):
        print(f"{o:<16}    -->    {c:<16}    -->    {r:<16}")
    print("-" * 70)

    # 5. Energy minimization breakdown
    print(f"\nConvergence in {iters} step(s): Retrieval accuracy: {accuracy:.1f}%")
    print("Lyapunov Energy Trajectory:")
    for step, e in enumerate(energies):
        print(f"  Step {step}: Energy = {e:8.2f}")

    assert recovered == original, "Network should faithfully reconstruct clean pattern!"
    print("\nSuccess: Memory pattern perfectly restored via attractor dynamics!")


if __name__ == "__main__":
    main()
