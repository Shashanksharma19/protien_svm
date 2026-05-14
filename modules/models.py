import numpy as np
import joblib
import os
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score, GridSearchCV

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def train_svm(X_train, y_train, kernel='rbf', C=1.0, gamma='scale'):
    """
    Train SVM classifier — primary algorithm for protein structural class prediction.
    Effective in high-dimensional spaces as per project methodology.
    """
    print(f"Training SVM (kernel={kernel}, C={C})...")
    model = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        probability=True,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("SVM training complete.")
    return model


def train_neural_network(X_train, y_train):
    """
    Train Neural Network (MLP) classifier.
    Deep learning technique for processing layered structures.
    """
    print("Training Neural Network (MLP)...")
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )
    model.fit(X_train, y_train)
    print("Neural Network training complete.")
    return model


def train_decision_tree(X_train, y_train):
    """
    Train Decision Tree classifier.
    Interpretable model for both categorical and numerical data.
    """
    print("Training Decision Tree...")
    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("Decision Tree training complete.")
    return model


def train_kmeans_clustering(X, n_clusters=4):
    """
    K-Means clustering to group proteins by structural similarity.
    """
    print(f"Running K-Means clustering (k={n_clusters})...")
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    model.fit(X)
    print("Clustering complete.")
    return model


def cross_validate_model(model, X, y, cv=5):
    """Cross-validate model for reliability check"""
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print(f"Cross-validation scores: {scores}")
    print(f"Mean: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


def tune_svm(X_train, y_train):
    """Hyperparameter tuning for SVM"""
    print("Tuning SVM hyperparameters...")
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01],
        'kernel': ['rbf', 'poly', 'sigmoid']
    }
    grid = GridSearchCV(SVC(probability=True, random_state=42),
                        param_grid, cv=3, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"Best params: {grid.best_params_}")
    print(f"Best score: {grid.best_score_:.4f}")
    return grid.best_estimator_


def save_model(model, name):
    """Save trained model"""
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    joblib.dump(model, path)
    print(f"Model saved: {path}")
    return path


def load_model(name):
    """Load a saved model"""
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


def train_all_models(X_train, y_train):
    """Train all three models and save them"""
    results = {}

    svm = train_svm(X_train, y_train)
    save_model(svm, "svm_model")
    results['svm'] = svm

    nn = train_neural_network(X_train, y_train)
    save_model(nn, "nn_model")
    results['neural_network'] = nn

    dt = train_decision_tree(X_train, y_train)
    save_model(dt, "dt_model")
    results['decision_tree'] = dt

    return results
