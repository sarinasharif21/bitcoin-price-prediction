# visualization.py

import matplotlib.pyplot as plt
import seaborn as sb

def plot_close_price(df):
    """
    Plot the Bitcoin closing price over time.
    
    Parameters:
        df (pd.DataFrame): Prepared DataFrame with 'Close' column.
    """
    plt.figure(figsize=(12,5))
    plt.plot(df["Close"])
    plt.title('Bitcoin Close Price', fontsize=15)
    plt.ylabel('Price in USD')
    plt.xlabel('Date')
    plt.show()

def plot_close_distribution(df):
    """
    Plot the distribution (histogram + density) of the closing price.
    
    Parameters:
        df (pd.DataFrame): Prepared DataFrame with 'Close' column.
    """
    plt.figure(figsize=(12,5))
    sb.histplot(df["Close"], kde=True, bins=50)  # sb.distplot is deprecated
    plt.title('Close Price Distribution')
    plt.show()

def plot_grouped_price_bar(df, numeric_cols=['Open', 'High', 'Low', 'Close']):
    """
    Group data by year, calculate mean prices, and plot bar charts for numeric columns.
    
    Parameters:
        df (pd.DataFrame): Prepared DataFrame with 'year' and numeric columns.
        numeric_cols (list): List of columns to plot.
    """
    data_grouped = df.groupby('year')[numeric_cols].mean()
    plt.figure(figsize=(12,7))
    for i, col in enumerate(numeric_cols):
        plt.subplot(2, 2, i+1)
        data_grouped[col].plot.bar()
        plt.title(f'{col} by Year')
    plt.tight_layout()
    plt.show()

def plot_target_pie(df):
    """
    Plot a pie chart showing the distribution of the target variable.
    
    Parameters:
        df (pd.DataFrame): Prepared DataFrame with 'target' column.
    """
    counts = df["target"].value_counts()
    plt.figure(figsize=(6,6))
    plt.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
    plt.title("Target Distribution")
    plt.show()
