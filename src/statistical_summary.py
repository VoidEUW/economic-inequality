import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def statistical_summary(df: pd.DataFrame) -> None:
    print("Statistical Summary:")
    print(df.describe())

    # Trying to visualize distrubutions of various features
    # to get a better understanding of the data
    meric_features = ['gdp_per_capita_usd', 'gini_coefficient', 'hdi_score', 'inflation_rate_pct', 'poverty_rate_pct', 'unemployment_rate_pct', 'literacy_rate_pct', 'life_expectancy_years', 'child_mortality_per_1000']

    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, feature in enumerate(meric_features):
        axes[i].hist(df[feature].dropna(), bins=30, color='skyblue', edgecolor='black')
        axes[i].set_title(f'Distribution of {feature}')
        axes[i].set_xlabel(feature.capitalize())
        axes[i].set_ylabel('Frequency')
        
    # axes[5].axis('off')  # Hide the empty subplot
    plt.tight_layout()

    plt.savefig('../paper/figures/feature_distributions.png', dpi=150, bbox_inches="tight")
    plt.savefig('../presentation/figures/feature_distributions.png', dpi=150, bbox_inches="tight")
    plt.show()