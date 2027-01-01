"""
Gale-Shapley Stable Matching Engine (Deferred Acceptance Algorithm)
Supports many-to-one matching with capacity constraints (e.g., Hospital-Resident Matching)
and formal stability verification to guarantee no blocking pairs exist.
"""

from collections import deque
from typing import Dict, List, Set, Tuple


class DeferredAcceptanceMatcher:
    def __init__(
        self,
        proposer_prefs: Dict[str, List[str]],
        receiver_prefs: Dict[str, List[str]],
        capacities: Dict[str, int],
    ):
        self.proposer_prefs = proposer_prefs
        self.receiver_prefs = receiver_prefs
        self.capacities = capacities

        # Precompute receiver rankings for O(1) preference lookups: lower rank = more preferred
        self.receiver_rank: Dict[str, Dict[str, int]] = {
            recv: {prop: rank for rank, prop in enumerate(prefs)}
            for recv, prefs in receiver_prefs.items()
        }

    def match(self, verbose: bool = False) -> Dict[str, List[str]]:
        """
        Executes proposer-optimal Deferred Acceptance.
        Returns a mapping of receiver -> list of matched proposers.
        """
        # Matches held by receivers
        receiver_matches: Dict[str, Set[str]] = {r: set() for r in self.capacities}
        # Tracks index of next proposal for each proposer
        next_proposal_idx: Dict[str, int] = {p: 0 for p in self.proposer_prefs}
        # Free proposers queue
        free_proposers = deque(self.proposer_prefs.keys())

        round_num = 1
        while free_proposers:
            proposer = free_proposers.popleft()
            pref_list = self.proposer_prefs[proposer]
            idx = next_proposal_idx[proposer]

            if idx >= len(pref_list):
                # Proposer has exhausted acceptable options
                continue

            receiver = pref_list[idx]
            next_proposal_idx[proposer] += 1

            # Receiver must also find proposer acceptable
            if receiver not in self.receiver_rank or proposer not in self.receiver_rank[receiver]:
                free_proposers.append(proposer)
                continue

            current_matched = receiver_matches[receiver]
            capacity = self.capacities.get(receiver, 1)

            if len(current_matched) < capacity:
                # Receiver has open capacity
                current_matched.add(proposer)
                if verbose:
                    print(f"  [R{round_num}] {proposer} -> {receiver} (Accepted into open slot)")
            else:
                # Receiver is full: find least preferred currently held candidate
                ranks = self.receiver_rank[receiver]
                worst_held = max(current_matched, key=lambda p: ranks[p])

                if ranks[proposer] < ranks[worst_held]:
                    # Proposer is preferred over worst held
                    current_matched.remove(worst_held)
                    current_matched.add(proposer)
                    free_proposers.append(worst_held)
                    if verbose:
                        print(f"  [R{round_num}] {proposer} -> {receiver} (Accepted; bumped {worst_held})")
                else:
                    # Rejected
                    free_proposers.append(proposer)
                    if verbose:
                        print(f"  [R{round_num}] {proposer} -> {receiver} (Rejected; preferred {worst_held})")
            round_num += 1

        # Sort matched proposers according to receiver's preference order
        return {
            r: sorted(matches, key=lambda p: self.receiver_rank[r].get(p, 999))
            for r, matches in receiver_matches.items()
        }

    def verify_stability(
        self, matches: Dict[str, List[str]]
    ) -> Tuple[bool, List[Tuple[str, str]]]:
        """
        Verifies stability. A matching is unstable if there is a blocking pair (p, r):
        1. Proposer p prefers receiver r over their assigned receiver (or p is unmatched and prefers r).
        2. Receiver r has vacant capacity OR prefers p over at least one currently matched proposer.
        """
        # Build reverse mapping: proposer -> assigned receiver
        assigned_receiver: Dict[str, str] = {}
        for r, assigned in matches.items():
            for p in assigned:
                assigned_receiver[p] = r

        blocking_pairs = []

        for p, p_prefs in self.proposer_prefs.items():
            curr_r = assigned_receiver.get(p)
            curr_p_rank = p_prefs.index(curr_r) if curr_r in p_prefs else len(p_prefs)

            # Check all receivers p prefers over curr_r
            for higher_r in p_prefs[:curr_p_rank]:
                if higher_r not in self.receiver_rank or p not in self.receiver_rank[higher_r]:
                    continue

                r_matches = matches.get(higher_r, [])
                cap = self.capacities.get(higher_r, 1)
                r_ranks = self.receiver_rank[higher_r]

                # Condition 2a: higher_r has remaining capacity
                if len(r_matches) < cap:
                    blocking_pairs.append((p, higher_r))
                    continue

                # Condition 2b: higher_r prefers p over its worst admitted candidate
                worst_held = max(r_matches, key=lambda m: r_ranks[m])
                if r_ranks[p] < r_ranks[worst_held]:
                    blocking_pairs.append((p, higher_r))

        return len(blocking_pairs) == 0, blocking_pairs


def main():
    print("=" * 62)
    print(" Gale-Shapley Stable Matching Engine (Hospital-Resident Demo)")
    print("=" * 62)

    # Residents (proposers) and their ranked hospital preferences
    resident_prefs = {
        "Alice":   ["General_Hospital", "City_Clinic", "St_Jude"],
        "Bob":     ["City_Clinic", "General_Hospital", "St_Jude"],
        "Charlie": ["General_Hospital", "St_Jude", "City_Clinic"],
        "Diana":   ["City_Clinic", "General_Hospital", "St_Jude"],
        "Evan":    ["General_Hospital", "City_Clinic", "St_Jude"],
        "Fiona":   ["St_Jude", "City_Clinic", "General_Hospital"],
    }

    # Hospitals (receivers) and their ranked resident preferences
    hospital_prefs = {
        "General_Hospital": ["Bob", "Alice", "Charlie", "Diana", "Evan", "Fiona"],
        "City_Clinic":      ["Alice", "Diana", "Bob", "Evan", "Charlie", "Fiona"],
        "St_Jude":          ["Charlie", "Fiona", "Evan", "Alice", "Bob", "Diana"],
    }

    # Hospital slot capacities
    capacities = {
        "General_Hospital": 2,
        "City_Clinic": 2,
        "St_Jude": 2,
    }

    print("\n[1] Market Setup:")
    print(f"  Proposers ({len(resident_prefs)} residents): {list(resident_prefs.keys())}")
    print(f"  Receivers ({len(hospital_prefs)} hospitals): {capacities}")

    print("\n[2] Executing Deferred Acceptance Algorithm:")
    matcher = DeferredAcceptanceMatcher(resident_prefs, hospital_prefs, capacities)
    final_matches = matcher.match(verbose=True)

    print("\n[3] Final Stable Allocation:")
    for hospital, residents in sorted(final_matches.items()):
        assigned_str = ", ".join(residents) if residents else "(None)"
        print(f"  {hospital:<18} (Cap: {capacities[hospital]}) -> [{assigned_str}]")

    print("\n[4] Stability Audit:")
    is_stable, blocking = matcher.verify_stability(final_matches)
    print(f"  Stable Matching Achieved : {is_stable}")
    print(f"  Blocking Pairs Found     : {blocking if blocking else 'None (Market equilibrium reached)'}")
    print("=" * 62)


if __name__ == "__main__":
    main()
