import sys
import os
import pandas as pd
import numpy as np
import torch

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model.training import ModelTrainer


def train_pipeline():
    # 1. Check for existing model
    model_path = 'models/rugpull_detector_v1.pth'
    existing_model = False

    if os.path.exists(model_path):
        print(f"🧠 Found existing brain at {model_path}. resuming training...")
        existing_model = True
    else:
        print("👶 No existing brain found. Creating new model from scratch...")

    # 2. Load Data
    data_path = 'data/processed/training_data.csv'
    if not os.path.exists(data_path):
        print("Data not found. Run generate_dataset.py first.")
        return

    df = pd.read_csv(data_path)

    feature_cols = [
        'liquidity_lock', 'dev_percentage', 'social_score',
        'volatility', 'concentration', 'contract_risk'
    ]

    X = df[feature_cols].values.astype(np.float32)
    y = df['is_rugpull'].values.astype(np.float32).reshape(-1, 1)

    # 3. Configure
    config = {
        'input_dim': 6,
        'hidden_dim': 64,
        'learning_rate': 0.001,  # Lower learning rate for fine-tuning
        'batch_size': 32,
        'epochs': 20  # Fewer epochs needed when fine-tuning
    }

    trainer = ModelTrainer(config)

    # 4. LOAD PREVIOUS WEIGHTS IF THEY EXIST
    if existing_model:
        try:
            trainer.model.load_state_dict(torch.load(model_path))
            print("✅ Successfully loaded previous knowledge.")
        except Exception as e:
            print(f"⚠️ Could not load weights (Architecture mismatch?): {e}")

    # 5. Train
    print("Starting training session...")
    results = trainer.train(X, y)

    print(f"\nSession Complete. Best Loss: {results['best_val_loss']:.4f}")

    # 6. Save updated brain
    torch.save(trainer.model.state_dict(), model_path)
    print("🧠 Knowledge updated and saved.")


if __name__ == "__main__":
    os.makedirs('models', exist_ok=True)
    train_pipeline()