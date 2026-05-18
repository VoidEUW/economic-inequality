import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation_heatmap(df: pd.DataFrame, save_path_paper: str = None, save_path_presentation: str = None) -> None:
    df_numeric = df.select_dtypes(include=[np.number]).copy()

    df_encoded = df_numeric.copy()

    correlation_matrix = df_encoded.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', center=0, square=True,  ax=ax, cbar_kws={'label': 'Correlation'})
    ax.set_title('Correlation Heatmap of Numerical Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path_paper:
        plt.savefig(save_path_paper, dpi=150, bbox_inches="tight")
    if save_path_presentation:
        plt.savefig(save_path_presentation, dpi=150, bbox_inches="tight")
    plt.show()