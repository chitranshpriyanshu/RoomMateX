import os
import pandas as pd
from src.data.feature_engine import HOBBY_COLS, pair_score
from src.graph.graph_builder import build_edges
from src.graph.matcher import max_weight_matching

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")
LAMBDA_ = 1.2
THRESHOLD = 0.4


def avg_score(pairs, score_fn):
    if not pairs:
        return 0.0
    return sum(score_fn(a, b) for a, b in pairs) / len(pairs)


def greedy_pair_same_gender(df, nodes, lambda_):
    pairs = []
    leftover = []
    by_gender = {}
    for idx in nodes:
        by_gender.setdefault(df.loc[idx, 'gender'], []).append(idx)

    for group_nodes in by_gender.values():
        used = set()
        for i in group_nodes:
            if i in used:
                continue
            best_j = None
            best_score = float("-inf")
            for j in group_nodes:
                if j != i and j not in used:
                    s = pair_score(df.loc[i], df.loc[j], lambda_=lambda_)[0]
                    if s > best_score:
                        best_score = s
                        best_j = j
            if best_j is not None:
                pairs.append((i, best_j))
                used.add(i)
                used.add(best_j)
            else:
                leftover.append(i)

    return pairs, leftover


def explain_pair(df, i, j):
    reasons = []
    a = df.loc[i]
    b = df.loc[j]

    if abs(a['sleep_time_norm'] - b['sleep_time_norm']) < 0.2:
        reasons.append("Similar sleep schedule")

    if abs(a['cleanliness_norm'] - b['cleanliness_norm']) < 0.2:
        reasons.append("Similar cleanliness level")

    if abs(a['social_norm'] - b['social_norm']) < 0.2:
        reasons.append("Similar social behavior")

    common_hobbies = [
        h.replace("hobby_", "")
        for h in HOBBY_COLS
        if h in df.columns and int(a[h]) == 1 and int(b[h]) == 1
    ]
    if common_hobbies:
        reasons.append(f"Common hobbies: {', '.join(common_hobbies)}")

    snore_clash = (
        a['snore_freq_norm'] * b['snore_sensitivity_norm']
        + b['snore_freq_norm'] * a['snore_sensitivity_norm']
    ) / 2.0
    if snore_clash < 0.25:
        reasons.append("Low snoring conflict")

    noise_clash = (
        a['friends_freq_norm'] * (1.0 - b['noise_tolerance_norm'])
        + b['friends_freq_norm'] * (1.0 - a['noise_tolerance_norm'])
    ) / 2.0
    if noise_clash < 0.25:
        reasons.append("Compatible noise tolerance")

    return reasons


def main():
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)

    edges = build_edges(df, lambda_=LAMBDA_, threshold=THRESHOLD)
    edge_weights = {}
    for a, b, w in edges:
        edge_weights[frozenset((a, b))] = w

    print(f"Total Nodes: {len(df)}")
    print(f"Total Edges: {len(edges)}")

    matches = list(max_weight_matching(edges))
    print(f"Total Matches (RoomMateX): {len(matches)}")

    matched_nodes = {n for pair in matches for n in pair}
    unmatched = [i for i in df.index if i not in matched_nodes]
    print(f"Unmatched after Blossom: {len(unmatched)}")

    fallback_pairs, leftover = greedy_pair_same_gender(df, unmatched, lambda_=LAMBDA_)
    final_pairs = matches + fallback_pairs
    match_set = {frozenset(p) for p in matches}

    def score_lookup(i, j):
        key = frozenset((i, j))
        if key in edge_weights:
            return edge_weights[key]
        return pair_score(df.loc[i], df.loc[j], lambda_=LAMBDA_)[0]

    greedy_pairs, _ = greedy_pair_same_gender(df, list(df.index), lambda_=LAMBDA_)
    print(f"Avg Score (Greedy Baseline): {avg_score(greedy_pairs, score_lookup):.3f}")
    print(f"Avg Score (RoomMateX Final): {avg_score(final_pairs, score_lookup):.3f}")

    print("\n=== FINAL ROOMMATE ASSIGNMENT (WITH REASONS) ===\n")
    for a, b in final_pairs:
        name_a = df.loc[a, 'name']
        name_b = df.loc[b, 'name']
        tag = "RoomMateX" if frozenset((a, b)) in match_set else "FALLBACK"
        score = score_lookup(a, b)

        print(f"{name_a}  <->  {name_b}   | {tag} | Score: {score:.3f}")
        reasons = explain_pair(df, a, b)
        if reasons:
            for r in reasons:
                print(f"   + {r}")
        else:
            print("   ! No strong similarity (fallback pairing)")
        print()

    if leftover:
        print("=== UNMATCHED STUDENTS ===")
        for idx in leftover:
            print(f"   - {df.loc[idx, 'name']} ({df.loc[idx, 'gender']})")


if __name__ == "__main__":
    main()
