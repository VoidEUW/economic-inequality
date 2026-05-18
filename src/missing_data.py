import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def check_missing_data(df: pd.DataFrame):
    missing_data = pd.DataFrame({
        'Feature': df.columns,
        'Missing Count': df.isnull().sum(),
        'Missing Percent': (df.isnull().sum() / len(df) * 100).round(2)
    })
    missing_data = missing_data[missing_data['Missing Count'] > 0].sort_values('Missing Percent', ascending=False)

    print(f'\nMissing Data Summary:')
    print(missing_data)