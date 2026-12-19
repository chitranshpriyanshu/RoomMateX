import numpy as np

NUMERIC_COLS = [
    'social_norm', 'english_norm', 'cleanliness_norm',
    'sleep_time_norm', 'noise_tolerance_norm',
    'irritability_norm', 'friends_freq_norm',
    'music_habit_norm', 'non_veg_freq_norm',
    'snore_freq_norm', 'snore_sensitivity_norm'
]

HOBBY_COLS = [
    'hobby_coding', 'hobby_music', 'hobby_sports',
    'hobby_gaming', 'hobby_studies', 'hobby_social'
]


def compute_cs(a, b, alpha=0.6):
    # Numeric trait similarity
    diff = np.abs(a[NUMERIC_COLS].astype(float) - b[NUMERIC_COLS].astype(float))
    cs_num = float(1 - diff.mean())

    # Hobby similarity (Jaccard index)
    h1 = a[HOBBY_COLS].astype(float).fillna(0).astype(int).to_numpy()
    h2 = b[HOBBY_COLS].astype(float).fillna(0).astype(int).to_numpy()

    intersection = int(np.sum((h1 > 0) & (h2 > 0)))
    union = int(np.sum((h1 > 0) | (h2 > 0)))
    cs_hobby = (intersection / union) if union > 0 else 0.0

    return float(alpha * cs_num + (1 - alpha) * cs_hobby)


def compute_cf(a, b):
    # Symmetric conflict terms: conflict rises when one person's behavior clashes with the other's sensitivity/tolerance
    snore = (
        float(a['snore_freq_norm']) * float(b['snore_sensitivity_norm'])
        + float(b['snore_freq_norm']) * float(a['snore_sensitivity_norm'])
    ) / 2.0
    noise = (
        float(a['friends_freq_norm']) * (1.0 - float(b['noise_tolerance_norm']))
        + float(b['friends_freq_norm']) * (1.0 - float(a['noise_tolerance_norm']))
    ) / 2.0
    sleep = abs(float(a['sleep_time_norm']) - float(b['sleep_time_norm']))
    irrit = (float(a['irritability_norm']) + float(b['irritability_norm'])) / 2.0

    return float(0.3 * snore + 0.3 * noise + 0.2 * sleep + 0.2 * irrit)


def pair_score(a, b, lambda_=1.2, alpha=0.6):
    cs = compute_cs(a, b, alpha=alpha)
    cf = compute_cf(a, b)
    return float(cs - lambda_ * (cf ** 2)), cs, cf
