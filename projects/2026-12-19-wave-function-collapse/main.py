"""
Wave Function Collapse (WFC) 2D Grid Generator
Demonstrates quantum-collapse-inspired procedural content generation
using domain entropy heuristics and AC-3 style constraint propagation.
"""

import random
from collections import deque

# Available terrain tiles, their visual glyphs, and neighbor compatibility
TILES = {
    "DEEP_WATER": {"glyph": "~", "compat": {"DEEP_WATER", "SHALLOW_WATER"}},
    "SHALLOW_WATER": {"glyph": "=", "compat": {"DEEP_WATER", "SHALLOW_WATER", "SAND"}},
    "SAND": {"glyph": ".", "compat": {"SHALLOW_WATER", "SAND", "GRASS"}},
    "GRASS": {"glyph": "\"", "compat": {"SAND", "GRASS", "FOREST"}},
    "FOREST": {"glyph": "A", "compat": {"GRASS", "FOREST", "MOUNTAIN"}},
    "MOUNTAIN": {"glyph": "^", "compat": {"FOREST", "MOUNTAIN"}},
}

ALL_TILES = set(TILES.keys())


class WaveFunctionCollapse2D:
    def __init__(self, width: int, height: int, seed: int = 42):
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        # Grid cells contain possible candidate tile states (superposition)
        self.grid = [[set(ALL_TILES) for _ in range(width)] for _ in range(height)]
        self.collapsed = False
        self.iterations = 0
        self.propagations = 0

    def _neighbors(self, r: int, c: int):
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.height and 0 <= nc < self.width:
                yield nr, nc

    def _find_lowest_entropy_cell(self):
        """Find uncollapsed cell with fewest valid remaining candidate states."""
        min_entropy = float("inf")
        candidates = []
        for r in range(self.height):
            for c in range(self.width):
                k = len(self.grid[r][c])
                if 1 < k < min_entropy:
                    min_entropy = k
                    candidates = [(r, c)]
                elif k == min_entropy and k > 1:
                    candidates.append((r, c))
        if not candidates:
            return None
        return self.rng.choice(candidates)

    def _propagate(self, start_r: int, start_c: int):
        """Propagate constraint reductions to adjacent neighbors using a queue."""
        queue = deque([(start_r, start_c)])
        while queue:
            cr, cc = queue.popleft()
            current_possibilities = self.grid[cr][cc]

            # Union of all tiles permitted by any current possible state
            allowed_for_neighbors = set()
            for tile in current_possibilities:
                allowed_for_neighbors.update(TILES[tile]["compat"])

            for nr, nc in self._neighbors(cr, cc):
                neighbor_domain = self.grid[nr][nc]
                # Prune impossible tiles from neighbor
                pruned = neighbor_domain.intersection(allowed_for_neighbors)
                if len(pruned) < len(neighbor_domain):
                    self.grid[nr][nc] = pruned
                    self.propagations += 1
                    queue.append((nr, nc))

    def step(self) -> bool:
        """Performs one observation (collapse) and propagation step."""
        target = self._find_lowest_entropy_cell()
        if target is None:
            self.collapsed = True
            return False

        r, c = target
        # Collapse superposition into a single chosen tile
        chosen_tile = self.rng.choice(sorted(self.grid[r][c]))
        self.grid[r][c] = {chosen_tile}
        self.iterations += 1
        self._propagate(r, c)
        return True

    def run(self):
        while self.step():
            pass

    def render(self) -> str:
        lines = []
        for row in self.grid:
            line = "".join(
                TILES[list(cell)[0]]["glyph"] if len(cell) == 1 else "?"
                for cell in row
            )
            lines.append(line)
        return "\n".join(lines)


def main():
    width, height, seed = 44, 16, 2026
    print(f"=== Wave Function Collapse 2D Map Generator ===")
    print(f"Grid Size: {width}x{height} | Random Seed: {seed}\n")

    wfc = WaveFunctionCollapse2D(width=width, height=height, seed=seed)
    wfc.run()

    print(wfc.render())
    print("\n--- Generation Statistics ---")
    print(f"Total Collapses (Decisions): {wfc.iterations}")
    print(f"Constraint Propagations   : {wfc.propagations}")
    
    tile_counts = {}
    for row in wfc.grid:
        for cell in row:
            t = list(cell)[0]
            tile_counts[t] = tile_counts.get(t, 0) + 1

    print("\nBiome Composition:")
    for name, meta in TILES.items():
        count = tile_counts.get(name, 0)
        pct = (count / (width * height)) * 100
        bar = "#" * int(pct // 3)
        print(f"  [{meta['glyph']}] {name:<14}: {count:>3} cells ({pct:5.1f}%) {bar}")


if __name__ == "__main__":
    main()
