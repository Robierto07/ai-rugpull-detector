import numpy as np
import pandas as pd
import os


def generate_complex_dataset(n_samples=10000):
    """
    Generates a larger, harder dataset with 'edge cases' to prevent overfitting.
    """
    print(f"Generating {n_samples} complex samples...")

    n_scams = n_samples // 2
    n_legit = n_samples // 2

    # --- 1. Liquidity Lock (Days) ---
    # TRICK: Some scams now lock liquidity for 1 year to look safe!
    scam_lock_short = np.random.exponential(scale=15, size=int(n_scams * 0.8))
    scam_lock_long = np.random.normal(loc=365, scale=30, size=int(n_scams * 0.2))  # 20% smart scams
    scam_lock = np.concatenate([scam_lock_short, scam_lock_long])

    legit_lock = np.random.normal(loc=365, scale=60, size=n_legit)

    # --- 2. Dev Percentage (0-1) ---
    # TRICK: Some legit projects keep tokens for 'marketing' (High dev hold)
    scam_dev = np.random.beta(a=5, b=2, size=n_scams)

    legit_dev_low = np.random.beta(a=1, b=10, size=int(n_legit * 0.9))
    legit_dev_high = np.random.uniform(0.2, 0.4, size=int(n_legit * 0.1))  # 10% risky looking legit
    legit_dev = np.concatenate([legit_dev_low, legit_dev_high])

    # --- 3. Social Score (0-1) ---
    # Scams usually bot their socials (high numbers, low engagement quality)
    # We'll model this as high variance
    scam_social = np.random.uniform(0.2, 0.9, size=n_scams)
    legit_social = np.random.beta(a=4, b=2, size=n_legit)

    # --- 4. Volatility ---
    scam_vol = np.random.normal(loc=0.8, scale=0.15, size=n_scams)
    legit_vol = np.random.normal(loc=0.3, scale=0.15, size=n_legit)

    # --- 5. Concentration ---
    scam_conc = np.random.beta(a=8, b=2, size=n_scams)
    legit_conc = np.random.beta(a=2, b=8, size=n_legit)

    # --- 6. Contract Risk Score ---
    # Even some legit contracts have minor warnings (score > 0)
    scam_risk = np.random.beta(a=7, b=3, size=n_scams)
    legit_risk = np.random.beta(a=1.5, b=8, size=n_legit)  # Slightly higher risk for legit

    # --- Combine & Shuffle ---
    X_scam = np.column_stack([scam_lock, scam_dev, scam_social, scam_vol, scam_conc, scam_risk])
    X_legit = np.column_stack([legit_lock, legit_dev, legit_social, legit_vol, legit_conc, legit_risk])

    y_scam = np.ones(n_scams)
    y_legit = np.zeros(n_legit)

    X = np.vstack([X_scam, X_legit])
    y = np.concatenate([y_scam, y_legit])

    # Add 5% random noise to everything to simulate real-world messiness
    noise = np.random.normal(0, 0.02, X.shape)
    X = X + noise

    # Clip to valid ranges (e.g., percentages 0-1, days > 0)
    X[:, 0] = np.maximum(X[:, 0], 0)  # Days cant be negative
    X[:, 1:] = np.clip(X[:, 1:], 0, 1)  # Others are 0-1

    # Shuffle
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    # Save
    df = pd.DataFrame(X, columns=[
        'liquidity_lock', 'dev_percentage', 'social_score',
        'volatility', 'concentration', 'contract_risk'
    ])
    df['is_rugpull'] = y

    os.makedirs('data/processed', exist_ok=True)
    output_path = 'data/processed/training_data.csv'
    df.to_csv(output_path, index=False)
    print(f"SUCCESS: Generated {n_samples} complex samples at {output_path}")


if __name__ == "__main__":
    generate_complex_dataset(n_samples=10000)