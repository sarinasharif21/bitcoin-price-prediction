# models.py

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

def prepare_data(df, feature_cols, target_col="target", test_size=0.15, random_state=2022):
    """
    Prepare features and target for modeling. Scale features and split into train/test sets.
    
    Parameters:
        df (pd.DataFrame): Prepared DataFrame.
        feature_cols (list): List of column names to use as features.
        target_col (str): Target column name.
        test_size (float): Fraction of data to use as test set.
        random_state (int): Random seed for reproducibility.
    
    Returns:
        x_train, x_test, y_train, y_test : Scaled and split data ready for modeling.
    """
    X = df[feature_cols]
    y = df[target_col]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    x_train, x_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )
    
    return x_train, x_test, y_train, y_test

def train_and_evaluate_models(x_train, x_test, y_train, y_test):
    """
    Train Logistic Regression, Decision Tree, and KNN classifiers and evaluate ROC-AUC.
    
    Parameters:
        x_train, x_test, y_train, y_test : Prepared and split data.
    
    Returns:
        dict: Dictionary with model names as keys and ROC-AUC scores as values.
    """
    models = [LogisticRegression(max_iter=20000), DecisionTreeClassifier(), KNeighborsClassifier()]
    results = {}
    
    for model in models:
        model.fit(x_train, y_train)
        roc_score = metrics.roc_auc_score(y_test, model.predict_proba(x_test)[:,1])
        results[type(model).__name__] = roc_score
        print(f"{type(model).__name__} ROC-AUC: {roc_score:.4f}")
    
    return results
