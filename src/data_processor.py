import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'raw_data.csv')
OUTPUT_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'cleaned_data.csv')


def run_cleaning_pipeline(input_file=INPUT_PATH, output_file=OUTPUT_PATH):
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Make sure the 'data' folder exists.")
        return None

    df = pd.read_csv(input_file)

    # 1. Strip whitespace from headers before mapping
    df.columns = df.columns.str.strip()

    # 2. Standardize Column Names (mapping raw survey text to code-friendly keys)
    column_mapping = {
        'Submission ID': 'sub_id',
        'Full Name': 'name',
        'Email Address': 'Email',
        'Email': 'Email',
        'Gender': 'gender',
        'Branch': 'branch',
        'How would you describe your social personality?': 'social',
        'English Proficiency': 'english',
        'Cleaniliness': 'cleanliness',
        'Cleanliness': 'cleanliness',
        'Sleep Time': 'sleep_time',
        'Noise Tolerance': 'noise_tolerance',
        'How easily do you get irritated by others?': 'irritability',
        'How often do you bring your firends to room?': 'friends_freq',
        'How often do you bring your friends to room?': 'friends_freq',
        'How do you usually listen to music?': 'music_habit',
        'How often do you eat Non-Veg?': 'non_veg_freq',
        'How often do you snore?': 'snore_freq',
        'How sensitive are you to snoring?': 'snore_sensitivity',
        '🎯 What do you do in your spare time?': 'hobbies_raw',
        'How much are you satisfied with your current roommate?': 'current_sat'
    }
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

    # 3. Clean Numeric Features & Normalize (0.0 to 1.0)
    numeric_cols = [
        'social', 'english', 'cleanliness', 'sleep_time', 'noise_tolerance',
        'irritability', 'friends_freq', 'music_habit', 'non_veg_freq',
        'snore_freq', 'snore_sensitivity'
    ]

    for col in numeric_cols:
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors='coerce')
        median_val = df[col].median()
        if pd.isna(median_val):
            median_val = 5.0
        df[col] = df[col].fillna(median_val).clip(0, 10)
        df[f'{col}_norm'] = df[col] / 10.0

    # 4. Hobby Vectorization (One-Hot Encoding)
    hobby_list = [
        'Coding / Tech', 'Music / Arts', 'Sports / Fitness',
        'Gaming', 'Studies / Academic focus', 'Social / Hanging out'
    ]

    hobbies_series = df['hobbies_raw'].fillna('').astype(str) if 'hobbies_raw' in df.columns else pd.Series('', index=df.index)
    for hobby in hobby_list:
        clean_hobby_name = f"hobby_{hobby.split(' / ')[0].lower().replace(' ', '_')}"
        df[clean_hobby_name] = hobbies_series.apply(
            lambda x, h=hobby: 1 if h.lower() in x.lower() else 0
        )

    # 5. Final Sanitization
    if 'name' in df.columns:
        df['name'] = df['name'].fillna('Unknown').astype(str).str.strip()
    if 'Email' in df.columns:
        df['Email'] = df['Email'].fillna('').astype(str).str.strip().str.lower()
    if 'gender' in df.columns:
        df['gender'] = df['gender'].fillna('Unknown').astype(str).str.strip().str.capitalize()
    if 'current_sat' in df.columns:
        df['current_sat'] = pd.to_numeric(df['current_sat'], errors='coerce').fillna(5.0)

    # 6. Save the cleaned result
    out_dir = os.path.dirname(output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"SUCCESS: Cleaned {len(df)} records.")
    print(f"Saved to: {output_file}")

    return df


if __name__ == "__main__":
    run_cleaning_pipeline(INPUT_PATH, OUTPUT_PATH)
