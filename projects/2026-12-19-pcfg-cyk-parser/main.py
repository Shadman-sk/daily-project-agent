import math
from collections import defaultdict


class PCFG:
    """Probabilistic Context-Free Grammar in Chomsky Normal Form (CNF)."""

    def __init__(self):
        # Binary rules: lhs -> (rhs1, rhs2) -> prob
        self.binary_rules = defaultdict(list)
        # Lexical / terminal rules: lhs -> word -> prob
        self.lexical_rules = defaultdict(list)

    def add_rule(self, lhs: str, rhs: tuple, prob: float):
        if len(rhs) == 1:
            self.lexical_rules[rhs[0]].append((lhs, math.log(prob)))
        elif len(rhs) == 2:
            self.binary_rules[lhs].append((rhs[0], rhs[1], math.log(prob)))
        else:
            raise ValueError("Rules must be CNF: 1 terminal or 2 non-terminals")

    def parse(self, sentence: str, start_symbol: str = "S"):
        tokens = sentence.strip().split()
        n = len(tokens)
        if n == 0:
            return None, float("-inf")

        # chart[i][j][non_terminal] = (best_log_prob, backpointer)
        chart = [[{} for _ in range(n)] for _ in range(n)]

        # 1. Base case: lexical / terminal rules for single words
        for i, word in enumerate(tokens):
            if word in self.lexical_rules:
                for lhs, log_p in self.lexical_rules[word]:
                    if lhs not in chart[i][i] or log_p > chart[i][i][lhs][0]:
                        chart[i][i][lhs] = (log_p, word)

        # 2. Dynamic programming: span lengths 2 to n
        for span in range(2, n + 1):
            for i in range(n - span + 1):
                j = i + span - 1
                for k in range(i, j):  # split point
                    left_cell = chart[i][k]
                    right_cell = chart[k + 1][j]
                    if not left_cell or not right_cell:
                        continue

                    for lhs, rules in self.binary_rules.items():
                        for b, c, rule_log_p in rules:
                            if b in left_cell and c in right_cell:
                                total_log_p = (
                                    rule_log_p
                                    + left_cell[b][0]
                                    + right_cell[c][0]
                                )
                                if (
                                    lhs not in chart[i][j]
                                    or total_log_p > chart[i][j][lhs][0]
                                ):
                                    chart[i][j][lhs] = (
                                        total_log_p,
                                        (k, b, c),
                                    )

        if start_symbol not in chart[0][n - 1]:
            return None, float("-inf")

        best_log_prob = chart[0][n - 1][start_symbol][0]

        # 3. Reconstruct most probable parse tree
        def build_tree(i, j, sym):
            entry = chart[i][j][sym][1]
            if isinstance(entry, str):  # Leaf terminal
                return (sym, entry)
            split_k, left_sym, right_sym = entry
            left_child = build_tree(i, split_k, left_sym)
            right_child = build_tree(split_k + 1, j, right_sym)
            return (sym, left_child, right_child)

        return build_tree(0, n - 1, start_symbol), best_log_prob


def format_tree(node, indent="", is_last=True):
    """Renders a parse tree as a clean ASCII tree diagram."""
    marker = "\u2514\u2500 " if is_last else "\u251c\u2500 "
    if len(node) == 2 and isinstance(node[1], str):
        return f"{indent}{marker}[{node[0]}] -> '{node[1]}'\n"
    sym, left, right = node
    next_indent = indent + ("   " if is_last else "\u2502  ")
    out = f"{indent}{marker}[{sym}]\n"
    out += format_tree(left, next_indent, False)
    out += format_tree(right, next_indent, True)
    return out

def to_sexpr(node):
    """Converts tree tuple to standard Lisp-style S-expression."""
    if len(node) == 2 and isinstance(node[1], str):
        return f"({node[0]} {node[1]})"
    return f"({node[0]} {to_sexpr(node[1])} {to_sexpr(node[2])})"


def main():
    pcfg = PCFG()

    # Non-terminal rules (CNF)
    rules = [
        ("S", ("NP", "VP"), 0.90),
        ("S", ("VP",), 0.10),
        ("VP", ("V", "NP"), 0.50),
        ("VP", ("VP", "PP"), 0.35),
        ("VP", ("V",), 0.15),
        ("NP", ("Det", "N"), 0.50),
        ("NP", ("NP", "PP"), 0.25),
        ("NP", ("N",), 0.25),
        ("PP", ("P", "NP"), 1.00),
        # Terminal rules
        ("Det", ("the",), 0.70),
        ("Det", ("a",), 0.30),
        ("N", ("astronomer",), 0.30),
        ("N", ("telescope",), 0.30),
        ("N", ("star",), 0.40),
        ("V", ("saw",), 1.00),
        ("P", ("with",), 1.00),
    ]

    for lhs, rhs, prob in rules:
        pcfg.add_rule(lhs, rhs, prob)

    # Classic prepositional phrase attachment ambiguity:
    # Did the astronomer use the telescope to see the star (VP attachment),
    # or did the star possess a telescope (NP attachment)?
    sentence = "the astronomer saw the star with a telescope"
    print(f"Input Sentence:\n  \"{sentence}\"\n")

    tree, log_p = pcfg.parse(sentence)
    if tree:
        prob = math.exp(log_p)
        print("Viterbi Best Parse Tree (ASCII):")
        print(format_tree(tree))
        print("S-Expression Notation:")
        print(f"  {to_sexpr(tree)}\n")
        print(f"Log Probability : {log_p:.4f}")
        print(f"Joint Prob (e^logp): {prob:.8e}")
        print("\nResolution:")
        print("  The grammar selected VP-attachment (saw [the star] [with a telescope])")
        print("  as the statistically favored semantic interpretation.")
    else:
        print("No valid parse found under the grammar.")


if __name__ == "__main__":
    main()
