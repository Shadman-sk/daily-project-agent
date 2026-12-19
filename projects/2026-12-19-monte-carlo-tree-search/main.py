import math
import random

ROWS, COLS = 6, 7


class ConnectFour:
    def __init__(self, board=None, turn=1):
        self.board = [row[:] for row in board] if board else [[0] * COLS for _ in range(ROWS)]
        self.turn = turn  # 1: X (first player), 2: O
        self.last_move = None

    def get_valid_moves(self):
        return [c for c in range(COLS) if self.board[0][c] == 0]

    def make_move(self, col):
        for r in reversed(range(ROWS)):
            if self.board[r][col] == 0:
                next_b = [row[:] for row in self.board]
                next_b[r][col] = self.turn
                st = ConnectFour(next_b, 3 - self.turn)
                st.last_move = (r, col, self.turn)
                return st
        return None

    def check_winner(self):
        if not self.last_move:
            return 0
        r, c, p = self.last_move
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            count = 1
            for direction in (1, -1):
                nr, nc = r + dr * direction, c + dc * direction
                while 0 <= nr < ROWS and 0 <= nc < COLS and self.board[nr][nc] == p:
                    count += 1
                    nr += dr * direction
                    nc += dc * direction
            if count >= 4:
                return p
        return 0

    def is_terminal(self):
        w = self.check_winner()
        if w != 0:
            return True, w
        if not self.get_valid_moves():
            return True, 0  # Draw
        return False, 0

    def render(self):
        symbols = {0: ".", 1: "X", 2: "O"}
        lines = [" ".join(symbols[v] for v in row) for row in self.board]
        lines.append("-" * (COLS * 2 - 1))
        lines.append(" ".join(str(i) for i in range(COLS)))
        return "\n".join(lines)


class MCTSNode:
    def __init__(self, state, parent=None, move=None):
        self.state = state
        self.parent = parent
        self.move = move
        self.children = {}
        self.visits = 0
        self.wins = 0.0
        self.untried_moves = state.get_valid_moves()
        random.shuffle(self.untried_moves)

    def ucb1(self, c=1.414):
        if self.visits == 0:
            return float("inf")
        return (self.wins / self.visits) + c * math.sqrt(math.log(self.parent.visits) / self.visits)

    def select_child(self):
        return max(self.children.values(), key=lambda node: node.ucb1())

    def expand(self):
        move = self.untried_moves.pop()
        next_state = self.state.make_move(move)
        child = MCTSNode(next_state, parent=self, move=move)
        self.children[move] = child
        return child

    def update(self, winner):
        self.visits += 1
        player_who_moved = 3 - self.state.turn
        if winner == player_who_moved:
            self.wins += 1.0
        elif winner == 0:
            self.wins += 0.5


def mcts_search(root_state, iterations=250):
    root = MCTSNode(root_state)
    for _ in range(iterations):
        node = root

        # 1. Selection
        while not node.untried_moves and node.children:
            node = node.select_child()

        # 2. Expansion
        if node.untried_moves:
            node = node.expand()

        # 3. Simulation (Rollout)
        sim_state = node.state
        terminal, winner = sim_state.is_terminal()
        while not terminal:
            moves = sim_state.get_valid_moves()
            sim_state = sim_state.make_move(random.choice(moves))
            terminal, winner = sim_state.is_terminal()

        # 4. Backpropagation
        while node is not None:
            node.update(winner)
            node = node.parent

    best_move = max(root.children.keys(), key=lambda m: root.children[m].visits)
    return best_move, root


def main():
    random.seed(42)
    print("=== Monte Carlo Tree Search (MCTS) Connect-4 Engine ===\n")
    game = ConnectFour()
    symbols = {1: "X (MCTS Agent)", 2: "O (Random Baseline)"}

    step = 1
    while True:
        terminal, winner = game.is_terminal()
        if terminal:
            break

        curr_player = game.turn
        if curr_player == 1:
            # MCTS Agent
            best_col, root = mcts_search(game, iterations=300)
            stats = [
                f"Col {c}: visits={node.visits}, win_rate={node.wins / node.visits:.1%}"
                for c, node in sorted(root.children.items())
            ]
            print(f"Turn {step} - {symbols[curr_player]} chose column {best_col}")
            print("   Search stats: " + "; ".join(stats))
            game = game.make_move(best_col)
        else:
            # Baseline Opponent: Random legal move
            opp_col = random.choice(game.get_valid_moves())
            print(f"Turn {step} - {symbols[curr_player]} chose column {opp_col}")
            game = game.make_move(opp_col)

        print(game.render())
        print()
        step += 1

    _, winner = game.is_terminal()
    if winner == 0:
        print("Game Over: It's a draw!")
    else:
        print(f"Game Over: Player {symbols[winner]} wins!")


if __name__ == "__main__":
    main()
