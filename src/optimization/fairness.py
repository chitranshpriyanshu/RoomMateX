import numpy as np


def compute_variance(scores):
    if len(scores) == 0:
        return 0.0
    return float(np.var(scores))


def improve_matching(pairs, score_lookup, gender_map=None):
    """2-opt swap local search that checks both (a,c)+(b,d) and (a,d)+(b,c)."""
    pairs = list(pairs)
    improved = True

    def compatible(x, y):
        if gender_map is None:
            return True
        return gender_map.get(x) == gender_map.get(y)

    while improved:
        improved = False

        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                a, b = pairs[i]
                c, d = pairs[j]

                current = score_lookup(a, b) + score_lookup(c, d)

                if compatible(a, c) and compatible(b, d):
                    swapped_1 = score_lookup(a, c) + score_lookup(b, d)
                    if swapped_1 > current + 1e-12:
                        pairs[i] = (a, c)
                        pairs[j] = (b, d)
                        improved = True
                        continue

                if compatible(a, d) and compatible(b, c):
                    swapped_2 = score_lookup(a, d) + score_lookup(b, c)
                    if swapped_2 > current + 1e-12:
                        pairs[i] = (a, d)
                        pairs[j] = (b, c)
                        improved = True

    return pairs
