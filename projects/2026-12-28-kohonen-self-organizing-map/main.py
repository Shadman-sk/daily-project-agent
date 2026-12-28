import math
import random


class SelfOrganizingMap:
    """Kohonen Self-Organizing Map for unsupervised topological mapping."""

    def __init__(self, width: int, height: int, dim: int, seed: int = 42):
        self.width = width
        self.height = height
        self.dim = dim
        self.rng = random.Random(seed)
        # Initialize codebook vectors uniformly in [0, 1]
        self.weights = [
            [[self.rng.random() for _ in range(dim)] for _ in range(width)]
            for _ in range(height)
        ]

    def _euclidean_sq(self, u: list[float], v: list[float]) -> float:
        return sum((a - b) ** 2 for a, b in zip(u, v))

    def find_bmu(self, vector: list[float]) -> tuple[int, int]:
        """Locate the Best Matching Unit (row, col) with minimum Euclidean distance."""
        best_dist = float("inf")
        best_pos = (0, 0)
        for r in range(self.height):
            for c in range(self.width):
                dist = self._euclidean_sq(vector, self.weights[r][c])
                if dist < best_dist:
                    best_dist = dist
                    best_pos = (r, c)
        return best_pos

    def train(
        self,
        data: list[list[float]],
        epochs: int = 400,
        init_lr: float = 0.5,
        init_radius: float | None = None,
    ) -> list[tuple[int, float]]:
        """Train the SOM over specified epochs using Gaussian neighborhood decay."""
        radius0 = init_radius or (max(self.width, self.height) / 2.0)
        time_const = epochs / math.log(max(radius0, 1.0001))
        loss_history = []

        for epoch in range(epochs):
            # Exponential decay of neighborhood radius and learning rate
            radius = radius0 * math.exp(-epoch / time_const)
            lr = init_lr * math.exp(-epoch / epochs)
            rad_sq_2 = 2.0 * (radius**2) if radius > 1e-4 else 1e-4

            sample = self.rng.choice(data)
            bmu_r, bmu_c = self.find_bmu(sample)

            # Update weights within neighborhood bounding box
            r_min, r_max = max(0, int(bmu_r - radius)), min(self.height, int(bmu_r + radius) + 1)
            c_min, c_max = max(0, int(bmu_c - radius)), min(self.width, int(bmu_c + radius) + 1)

            for r in range(r_min, r_max):
                for c in range(c_min, c_max):
                    dist_sq = (r - bmu_r) ** 2 + (c - bmu_c) ** 2
                    if dist_sq <= radius**2:
                        influence = math.exp(-dist_sq / rad_sq_2)
                        node = self.weights[r][c]
                        for d in range(self.dim):
                            node[d] += lr * influence * (sample[d] - node[d])

            if epoch % (max(1, epochs // 5)) == 0 or epoch == epochs - 1:
                loss_history.append((epoch, self.quantization_error(data)))

        return loss_history

    def quantization_error(self, data: list[list[float]]) -> float:
        """Mean Euclidean distance between data points and their corresponding BMUs."""
        total = 0.0
        for vec in data:
            r, c = self.find_bmu(vec)
            total += math.sqrt(self._euclidean_sq(vec, self.weights[r][c]))
        return total / len(data)


def render_ansi_map(som: SelfOrganizingMap) -> None:
    """Render the 3D RGB weight grid using ANSI 24-bit background color escape codes."""
    for r in range(som.height):
        row_cells = []
        for c in range(som.width):
            w = som.weights[r][c]
            rgb = [max(0, min(255, int(w[i] * 255))) for i in range(3)]
            row_cells.append(f"\033[48;2;{rgb[0]};{rgb[1]};{rgb[2]}m  \033[0m")
        print("".join(row_cells))


def main() -> None:
    # 3D RGB color training dataset (Primary & Secondary colors)
    colors = {
        "Red": [1.0, 0.0, 0.0],
        "Green": [0.0, 1.0, 0.0],
        "Blue": [0.0, 0.0, 1.0],
        "Yellow": [1.0, 1.0, 0.0],
        "Cyan": [0.0, 1.0, 1.0],
        "Magenta": [1.0, 0.0, 1.0],
        "Black": [0.0, 0.0, 0.0],
        "White": [1.0, 1.0, 1.0],
    }
    train_data = list(colors.values())

    grid_size = 14
    print(f"Initializing {grid_size}x{grid_size} SOM with 3D color vectors...")
    som = SelfOrganizingMap(width=grid_size, height=grid_size, dim=3, seed=7)

    initial_qe = som.quantization_error(train_data)
    print(f"Initial Quantization Error: {initial_qe:.4f}")

    print("\nTraining Kohonen SOM for 500 epochs...")
    history = som.train(train_data, epochs=500, init_lr=0.6)
    for epoch, qe in history:
        print(f"  Epoch {epoch:3d} | Quantization Error: {qe:.4f}")

    print("\nTrained Color Manifold (ANSI 24-bit truecolor grid):")
    render_ansi_map(som)

    print("\nEvaluation on Unseen Test Colors (Best Matching Units):")
    test_colors = {
        "Orange": [1.0, 0.5, 0.0],
        "Purple": [0.5, 0.0, 0.5],
        "Lime": [0.5, 1.0, 0.0],
        "Navy": [0.0, 0.0, 0.5],
    }
    for name, vec in test_colors.items():
        r, c = som.find_bmu(vec)
        bmu_rgb = [round(v, 2) for v in som.weights[r][c]]
        print(f"  {name:7s} {vec} -> Grid ({r:2d}, {c:2d}) | Node RGB: {bmu_rgb}")


if __name__ == "__main__":
    main()
