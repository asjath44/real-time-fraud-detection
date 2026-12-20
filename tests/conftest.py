import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from fraud_detection.data import generate_transactions
from fraud_detection.features import build_features
from fraud_detection.model import train_and_evaluate

@pytest.fixture(scope="session")
def small_df():
    return generate_transactions(n=6000, n_accounts=400, seed=7)

@pytest.fixture(scope="session")
def trained(small_df):
    return train_and_evaluate(small_df, build_features(small_df), save=False)
