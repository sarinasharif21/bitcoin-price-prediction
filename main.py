# main.py
# Main script to run the Bitcoin price prediction project

from src.data_preparation import load_and_prepare_data
from src.visualization import (
    plot_close_price,
    plot_close_distribution,
    plot_grouped_price_bar,
    plot_target_pie
)
from src.models import prepare_data, train_and_evaluate_models

# 1. Load and prepare data
data_file = "data/bitcoin_2013_2025.csv"  # Make sure CSV is in the 'data/' folder
df = load_and_prepare_data(data_file)

# 2. Visualizations
plot_close_price(df)
plot_close_distribution(df)
plot_grouped_price_bar(df)
plot_target_pie(df)

# 3. Prepare data for modeling
feature_cols = ["is_quarter_end", "open-close", "high-low"]
x_train, x_test, y_train, y_test = prepare_data(df, feature_cols)

# 4. Train and evaluate models
results = train_and_evaluate_models(x_train, x_test, y_train, y_test)

# 5. Optional: print summary
print("\nModel Evaluation Summary:")
for model_name, roc_score in results.items():
    print(f"{model_name}: ROC-AUC = {roc_score:.4f}")
