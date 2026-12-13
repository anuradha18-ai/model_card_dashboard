"""Dataset loading and stratified splitting."""
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, DATA_URL, FEATURE_NAMES, TARGET_NAME, Config


def load_dataset(path=DATA_PATH, download_if_missing: bool = True) -> pd.DataFrame:
    """Load the Mammography dataset (11,183 rows, ~2.3% positive class).

    The file is bundled with the project; it is re-downloaded if it is missing.
    """
    if not path.exists():
        if not download_if_missing:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)

    raw = pd.read_csv(path, header=None, names=FEATURE_NAMES + [TARGET_NAME], quotechar='"')
    # Labels are stored as the strings '-1' / '1' (with literal apostrophes).
    raw[TARGET_NAME] = (raw[TARGET_NAME].astype(str).str.strip("'") == "1").astype(int)
    return raw


def split_features_target(df: pd.DataFrame):
    return df[FEATURE_NAMES], df[TARGET_NAME]


def stratified_split(X, y, config: Config):
    """Stratify so the rare class appears in both train and test in equal proportion."""
    return train_test_split(X, y, test_size=config.test_size, stratify=y,
                            random_state=config.random_state)
