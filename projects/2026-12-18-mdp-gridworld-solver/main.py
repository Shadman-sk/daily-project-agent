from typing import Dict, List, Tuple

Action = str
State = Tuple[int, int]
Transition = Tuple[float, State, float]  # prob, next_state, reward


class GridWorldMDP:
    """Classic gridworld with stochastic transitions and obstacles."""

    ACTIONS: Dict[Action, Tuple[int, int]] = {
        "N": (-1, 0),
        "S": (1, 0),
        "E": (0, 1),
        "W": (0, -1),
    }
    SLIP_LEFT = {"N": "W", "W": "S", "S": "E", "E": "N"}
    SLIP_RIGHT = {"N": "E", "E": "S", "S": "W", "W": "N"}

    def __init__(
        self,
        rows: int,
        cols: int,
        walls: List[State],
        terminals: Dict[State, float],
        noise: float = 0.2,
        step_cost: float = -0.04,
    ):
        self.rows = rows
        self.cols = cols
        self.walls = set(walls)
        self.terminals = terminals
        self.noise = noise
        self.step_cost = step_cost
        self.states = [
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if (r, c) not in self.walls
        ]

    def _step(self, s: State, a: Action) -> State:
        dr, dc = self.ACTIONS[a]
        nr, nc = s[0] + dr, s[1] + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.walls:
            return (nr, nc)
        return s

    def transitions(self, s: State, a: Action) -> List[Transition]:
        if s in self.terminals:
            return []
        outcomes = [
            (1.0 - self.noise, a),
            (self.noise / 2.0, self.SLIP_LEFT[a]),
            (self.noise / 2.0, self.SLIP_RIGHT[a]),
        ]
        results = []
        for prob, act in outcomes:
            nxt = self._step(s, act)
            rew = self.terminals[nxt] if nxt in self.terminals else self.step_cost
            results.append((prob, nxt, rew))
        return results


def value_iteration(
    mdp: GridWorldMDP, gamma: float = 0.99, theta: float = 1e-4
) -> Tuple[Dict[State, float], Dict[State, Action], int]:
    V = {s: 0.0 for s in mdp.states}
    for s, rew in mdp.terminals.items():
        V[s] = rew

    iterations = 0
    while True:
        iterations += 1
        delta = 0.0
        new_V = V.copy()
        for s in mdp.states:
            if s in mdp.terminals:
                continue
            best_q = max(
                sum(p * (r + gamma * V[ns]) for p, ns, r in mdp.transitions(s, a))
                for a in mdp.ACTIONS
            )
            delta = max(delta, abs(V[s] - best_q))
            new_V[s] = best_q
        V = new_V
        if delta < theta:
            break

    policy = {}
    for s in mdp.states:
        if s in mdp.terminals:
            continue
        policy[s] = max(
            mdp.ACTIONS.keys(),
            key=lambda a: sum(
                p * (r + gamma * V[ns]) for p, ns, r in mdp.transitions(s, a)
            ),
        )
    return V, policy, iterations


def policy_iteration(
    mdp: GridWorldMDP, gamma: float = 0.99, eval_theta: float = 1e-4
) -> Tuple[Dict[State, float], Dict[State, Action], int]:
    non_term = [s for s in mdp.states if s not in mdp.terminals]
    policy = {s: "N" for s in non_term}
    V = {s: 0.0 for s in mdp.states}
    for s, rew in mdp.terminals.items():
        V[s] = rew

    iterations = 0
    while True:
        iterations += 1
        # Policy Evaluation
        while True:
            delta = 0.0
            for s in non_term:
                a = policy[s]
                val = sum(
                    p * (r + gamma * V[ns]) for p, ns, r in mdp.transitions(s, a)
                )
                delta = max(delta, abs(V[s] - val))
                V[s] = val
            if delta < eval_theta:
                break

        # Policy Improvement
        stable = True
        for s in non_term:
            old_a = policy[s]
            best_a = max(
                mdp.ACTIONS.keys(),
                key=lambda a: sum(
                    p * (r + gamma * V[ns]) for p, ns, r in mdp.transitions(s, a)
                ),
            )
            if best_a != old_a:
                policy[s] = best_a
                stable = False
        if stable:
            break
    return V, policy, iterations


def print_grid(mdp: GridWorldMDP, V: Dict[State, float], policy: Dict[State, Action]):
    arrows = {"N": "  ↑  ", "S": "  ↓  ", "E": "  →  ", "W": "  ←  "}
    print("\n--- State Values ---")
    for r in range(mdp.rows):
        row_str = "|"
        for c in range(mdp.cols):
            s = (r, c)
            if s in mdp.walls:
                row_str += "  ####  |"
            else:
                row_str += f" {V[s]:6.2f} |"
        print(row_str)

    print("\n--- Optimal Policy ---")
    for r in range(mdp.rows):
        row_str = "|"
        for c in range(mdp.cols):
            s = (r, c)
            if s in mdp.walls:
                row_str += "  ####  |"
            elif s in mdp.terminals:
                rew = mdp.terminals[s]
                row_str += f" {'+GOAL' if rew > 0 else '-TRAP'} |"
            else:
                row_str += f"{arrows[policy[s]]}|"
        print(row_str)


def main():
    print("Markov Decision Process (MDP) Solver: GridWorld Demo")
    # Russell & Norvig 3x4 classic grid
    mdp = GridWorldMDP(
        rows=3,
        cols=4,
        walls=[(1, 1)],
        terminals={(0, 3): 1.0, (1, 3): -1.0},
        noise=0.2,
        step_cost=-0.04,
    )

    print("\n[1] Running Value Iteration (gamma=0.99)...")
    v_vals, v_policy, v_iters = value_iteration(mdp, gamma=0.99)
    print(f"Converged in {v_iters} iterations.")
    print_grid(mdp, v_vals, v_policy)

    print("\n[2] Running Policy Iteration (gamma=0.99)...")
    p_vals, p_policy, p_iters = policy_iteration(mdp, gamma=0.99)
    print(f"Converged in {p_iters} outer policy improvement iterations.")

    # Verification
    matches = all(v_policy[s] == p_policy[s] for s in v_policy)
    print(f"\nBoth algorithms produced identical policies: {matches}")


if __name__ == "__main__":
    main()
