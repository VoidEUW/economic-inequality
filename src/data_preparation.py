import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings


def prepare_notebook() -> None:
    warnings.filterwarnings("ignore")

    try:
        from IPython import get_ipython
        ipython = get_ipython()
        if ipython is not None:
            ipython.run_line_magic("matplotlib", "inline")
    except Exception:
        pass

    plt.style.use("seaborn-v0_8-darkgrid")
    sns.set_palette("husl")

    print("✅ Libraries have loaded")


def load_data(path: str) -> pd.DataFrame:
    # Source https://www.kaggle.com/datasets/hamnamunir/global-poverty-and-economic-inequality-2015-2024
    df = pd.read_csv(path)

    print("✅ Data has been loaded")
    return df

def data_summary(df: pd.DataFrame) -> None:
    print(f"Dataset shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head(10))
    print(f'\nData Types & Missing Values:')
    print(df.info())