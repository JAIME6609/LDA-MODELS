# -*- coding: utf-8 -*-
"""
===============================================================================
ROBUST_LDA_WINE_REPRODUCIBLE_FRAMEWORK.py
===============================================================================

Complete academic Python script for a reproducible, publication-oriented study of
Linear Discriminant Analysis (LDA), Principal Component Analysis (PCA), PCA+LDA,
multiclass classification, hyperparameter optimization, diagnostic testing, and
model interpretability using the Wine dataset available through scikit-learn.

The script was designed to support an article structured as follows:
    Section 5.1: Data structure, exploratory evidence, and statistical diagnostics.
    Section 5.2: Discriminant geometry, dimensionality reduction, and feature space.
    Section 5.3: Predictive validation, optimization, and interpretability.

All figures and tables are exported automatically into three subfolders named
5.1, 5.2, and 5.3. The code also creates an Excel workbook and a ZIP file with
all generated results.

The script applies and documents forty concrete methodological improvements:
reproducibility, scaling, leakage control, stratified validation, explicit
holdout evaluation, manual robust LDA, PCA/LDA comparison, ROC and PR analysis,
hyperparameter optimization, pruning, feature importance, automatic exporting,
and a structured HTML report.

The code is intentionally verbose because it is intended for research reporting,
teaching, methodological auditability, and manuscript reproducibility.

Main requirements:
    numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, openpyxl

If a package is missing, the script attempts to install it with pip before
execution. The automatic installation step may be disabled by setting
AUTO_INSTALL_MISSING_PACKAGES = False.
===============================================================================
"""

# =============================================================================
# 0. PACKAGE CHECKING AND INSTALLATION
# =============================================================================

import importlib
import subprocess
import sys

AUTO_INSTALL_MISSING_PACKAGES = True

REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "openpyxl": "openpyxl",
}


def ensure_required_packages(package_map, auto_install=True):
    """
    Verifies that all required packages are available. If a package is missing
    and auto_install=True, the function installs it through pip.

    This block makes the script easier to execute in Spyder, Anaconda Prompt,
    Jupyter, and plain Python environments.
    """
    missing = []
    for import_name, pip_name in package_map.items():
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append((import_name, pip_name))

    if missing and not auto_install:
        message = "Missing packages: " + ", ".join([m[1] for m in missing])
        raise ImportError(message)

    for import_name, pip_name in missing:
        print(f"Installing missing package: {pip_name}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])


ensure_required_packages(REQUIRED_PACKAGES, AUTO_INSTALL_MISSING_PACKAGES)

# =============================================================================
# 1. IMPORTS
# =============================================================================

import json
import os
import re
import shutil
import time
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import seaborn as sns

from scipy.stats import chi2, randint, shapiro, zscore

from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# =============================================================================
# 2. GENERAL CONFIGURATION
# =============================================================================

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_SPLITS = 5
CONFIDENCE_ELLIPSE_STD = 2.0
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

ROOT_OUTPUT_DIR = Path.cwd() / f"article_LDA_wine_results_{TIMESTAMP}"
SECTION_51_DIR = ROOT_OUTPUT_DIR / "5.1_data_structure_exploratory_diagnostics"
SECTION_52_DIR = ROOT_OUTPUT_DIR / "5.2_discriminant_geometry_dimensionality_reduction"
SECTION_53_DIR = ROOT_OUTPUT_DIR / "5.3_predictive_validation_optimization_interpretability"
TABLES_DIR = ROOT_OUTPUT_DIR / "all_tables"
FIGURES_DIR = ROOT_OUTPUT_DIR / "all_figures"
REPORT_DIR = ROOT_OUTPUT_DIR / "report"

for directory in [
    ROOT_OUTPUT_DIR,
    SECTION_51_DIR,
    SECTION_52_DIR,
    SECTION_53_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    REPORT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
COLOR_PALETTE = sns.color_palette("colorblind")

IMPROVEMENTS_APPLIED = {
    1: "Standardize variables before applying LDA and PCA.",
    2: "Separate training and testing subsets before fitting any transformation.",
    3: "Use scikit-learn Pipeline objects to encapsulate preprocessing and modeling.",
    4: "Use explicit stratified train-test splitting.",
    5: "Set random_state in all stochastic procedures.",
    6: "Apply StratifiedKFold cross-validation.",
    7: "Report accuracy, precision, recall, and macro F1-score.",
    8: "Include a complete classification report for the best holdout model.",
    9: "Plot a normalized confusion matrix.",
    10: "Add multiclass ROC curves under a one-vs-rest strategy.",
    11: "Calculate macro and micro averaged AUC indicators.",
    12: "Add multiclass precision-recall curves.",
    13: "Compare LDA as a transformer and LDA as a direct classifier.",
    14: "Compare multiple classifiers on transformed feature spaces.",
    15: "Use GridSearchCV for hyperparameter optimization.",
    16: "Use RandomizedSearchCV for hyperparameter exploration.",
    17: "Tune Random Forest hyperparameters.",
    18: "Prune the Decision Tree with cost-complexity pruning.",
    19: "Compare original standardized variables against LDA-projected variables.",
    20: "Compare PCA, LDA, and PCA+LDA pipelines.",
    21: "Correct manual explained-variance computation using real positive eigenvalues.",
    22: "Use the Moore-Penrose pseudoinverse instead of a direct matrix inverse.",
    23: "Regularize the within-class scatter matrix.",
    24: "Vectorize the scatter-matrix computation by class.",
    25: "Validate the dimensions of within-class and between-class scatter matrices.",
    26: "Infer the feature dimension from X.shape[1], never hard-code it.",
    27: "Document the mathematical meaning of scatter matrices and eigenvectors.",
    28: "Export result tables to CSV and Excel.",
    29: "Save all figures automatically as high-resolution PNG files.",
    30: "Use descriptive titles, legends, and class names in all figures.",
    31: "Use an accessible, academic color palette.",
    32: "Add confidence ellipses in PCA and LDA projections.",
    33: "Plot Random Forest feature importance.",
    34: "Plot LDA discriminant coefficients and loadings.",
    35: "Add exploratory histograms, boxplots, and a correlation heatmap.",
    36: "Detect outliers with z-score and interquartile-range criteria.",
    37: "Run Shapiro-Wilk normality tests by variable and class.",
    38: "Approximate Box's M test for equality of covariance matrices.",
    39: "Organize the analysis into reusable functions.",
    40: "Generate an automatic HTML report with paths, tables, and figures.",
}

# =============================================================================
# 3. UTILITY FUNCTIONS
# =============================================================================


def safe_filename(text, max_length=140):
    """Creates a filesystem-safe filename from a title or table name."""
    text = str(text).strip()
    text = re.sub(r"[^A-Za-z0-9_\-\s\.]+", "", text)
    text = re.sub(r"[\s\-]+", "_", text)
    return text[:max_length]


def save_figure(fig, filename, section_dir, registry):
    """
    Saves a Matplotlib figure in the section folder and in the global figure
    folder. Figures are exported at 300 dpi for publication-quality reporting.
    """
    figure_path = section_dir / filename
    fig.tight_layout()
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    global_path = FIGURES_DIR / filename
    if figure_path != global_path:
        shutil.copy2(figure_path, global_path)
    plt.close(fig)
    registry.append(figure_path)
    return figure_path


def save_table(df, name, section_dir, table_registry):
    """
    Saves a DataFrame as CSV in the corresponding section folder and in the
    global tables folder.
    """
    filename = f"{safe_filename(name)}.csv"
    path = section_dir / filename
    df.to_csv(path, index=True, encoding="utf-8-sig")
    global_path = TABLES_DIR / filename
    if path != global_path:
        shutil.copy2(path, global_path)
    table_registry[name] = {"dataframe": df, "path": path, "section": section_dir.name}
    return path


def dataframe_to_html(df, max_rows=30):
    """Converts a DataFrame into a compact HTML table for the automatic report."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return "<p>No table available.</p>"
    return df.head(max_rows).to_html(classes="academic-table", border=0, justify="center")


def export_excel_workbook(table_registry):
    """Exports all stored DataFrames into a single Excel workbook."""
    excel_path = TABLES_DIR / "complete_tables_LDA_wine_framework.xlsx"
    used_sheet_names = set()
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for table_name, payload in table_registry.items():
            df = payload["dataframe"]
            sheet = re.sub(r"[\[\]\:\*\?\/\\]", "_", str(table_name))[:28]
            original_sheet = sheet
            counter = 1
            while sheet in used_sheet_names:
                sheet = f"{original_sheet[:24]}_{counter}"
                counter += 1
            used_sheet_names.add(sheet)
            df.to_excel(writer, sheet_name=sheet, index=True)
    return excel_path

# =============================================================================
# 4. STATISTICAL DIAGNOSTICS
# =============================================================================


def detect_outliers(X_df):
    """
    Detects outliers with two complementary rules:
        1. Absolute z-score greater than 3.
        2. Interquartile range outside Q1 - 1.5*IQR or Q3 + 1.5*IQR.
    """
    z_scores = np.abs(zscore(X_df, nan_policy="omit"))
    z_count = pd.Series((z_scores > 3).sum(axis=0), index=X_df.columns, name="z_score_outliers")
    q1 = X_df.quantile(0.25)
    q3 = X_df.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    iqr_count = (((X_df < lower) | (X_df > upper)).sum(axis=0)).rename("iqr_outliers")
    summary = pd.concat([z_count, iqr_count], axis=1)
    summary["combined_flag_count"] = summary["z_score_outliers"] + summary["iqr_outliers"]
    return summary


def shapiro_by_class(df, feature_names, class_names):
    """Runs Shapiro-Wilk tests by feature and class."""
    rows = []
    for class_id, class_name in enumerate(class_names):
        subset = df.loc[df["class_id"] == class_id]
        for feature in feature_names:
            values = subset[feature].dropna().values
            if len(values) < 3:
                stat, p_value, interpretation = np.nan, np.nan, "insufficient sample size"
            else:
                stat, p_value = shapiro(values)
                interpretation = "compatible with univariate normality" if p_value >= 0.05 else "possible normality departure"
            rows.append({
                "class": class_name,
                "feature": feature,
                "shapiro_statistic": stat,
                "p_value": p_value,
                "interpretation": interpretation,
            })
    return pd.DataFrame(rows)


def box_m_test(X_array, y_array, epsilon=1e-8):
    """
    Approximate Box's M test for equality of class covariance matrices.

    The test is used as a diagnostic guide for the covariance homogeneity
    assumption behind classical LDA. It must not be interpreted mechanically,
    because it is sensitive to deviations from multivariate normality.
    """
    X_array = np.asarray(X_array, dtype=float)
    y_array = np.asarray(y_array)
    classes = np.unique(y_array)
    n_total, p = X_array.shape
    g = len(classes)

    covariances = []
    class_sizes = []
    pooled = np.zeros((p, p))

    for cls in classes:
        X_cls = X_array[y_array == cls]
        n_cls = X_cls.shape[0]
        cov_cls = np.cov(X_cls, rowvar=False) + epsilon * np.eye(p)
        covariances.append(cov_cls)
        class_sizes.append(n_cls)
        pooled += (n_cls - 1) * cov_cls

    pooled /= (n_total - g)
    pooled += epsilon * np.eye(p)

    def stable_logdet(matrix):
        sign, logdet = np.linalg.slogdet(matrix)
        if sign <= 0:
            sign, logdet = np.linalg.slogdet(matrix + 1e-6 * np.eye(matrix.shape[0]))
        return logdet

    M = (n_total - g) * stable_logdet(pooled)
    for n_cls, cov_cls in zip(class_sizes, covariances):
        M -= (n_cls - 1) * stable_logdet(cov_cls)

    correction = ((2 * p ** 2 + 3 * p - 1) / (6 * (p + 1) * (g - 1))) * (
        sum([1 / (n - 1) for n in class_sizes]) - 1 / (n_total - g)
    )
    chi_square = M * (1 - correction)
    df = int(p * (p + 1) * (g - 1) / 2)
    p_value = chi2.sf(chi_square, df)
    interpretation = "covariance equality not rejected" if p_value >= 0.05 else "possible covariance inequality"

    return pd.DataFrame([{
        "box_m": M,
        "chi_square_approximation": chi_square,
        "degrees_of_freedom": df,
        "p_value": p_value,
        "interpretation": interpretation,
    }])

# =============================================================================
# 5. EXPLORATORY FIGURES
# =============================================================================


def plot_exploratory_figures(df, X_df, feature_names, registry):
    """Creates histograms, boxplots, and a correlation heatmap."""
    n_features = len(feature_names)
    n_cols = 4
    n_rows = int(np.ceil(n_features / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 14))
    axes = axes.ravel()
    for idx, feature in enumerate(feature_names):
        sns.histplot(data=df, x=feature, hue="class", kde=True, element="step", palette=COLOR_PALETTE, ax=axes[idx])
        axes[idx].set_title(f"Distribution of {feature}")
        axes[idx].set_xlabel(feature)
        axes[idx].set_ylabel("Frequency")
    for idx in range(n_features, len(axes)):
        axes[idx].axis("off")
    fig.suptitle("Histograms by chemical feature and class", fontsize=16, fontweight="bold")
    save_figure(fig, "01_histograms_by_feature_and_class.png", SECTION_51_DIR, registry)

    long_df = df.melt(id_vars=["class_id", "class"], value_vars=feature_names, var_name="feature", value_name="value")
    fig, ax = plt.subplots(figsize=(18, 8))
    sns.boxplot(data=long_df, x="feature", y="value", hue="class", palette=COLOR_PALETTE, ax=ax)
    ax.set_title("Boxplots by chemical feature and class", fontsize=15, fontweight="bold")
    ax.set_xlabel("Chemical feature")
    ax.set_ylabel("Observed value")
    ax.tick_params(axis="x", rotation=75)
    ax.legend(title="Class", loc="upper right")
    save_figure(fig, "02_boxplots_by_feature_and_class.png", SECTION_51_DIR, registry)

    correlations = X_df.corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(correlations, annot=True, fmt=".2f", cmap="viridis", square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlation map of wine chemical variables", fontsize=15, fontweight="bold")
    save_figure(fig, "03_correlation_heatmap.png", SECTION_51_DIR, registry)
    return correlations

# =============================================================================
# 6. MANUAL ROBUST LDA
# =============================================================================


def robust_manual_lda(X_array, y_array, n_components=2, regularization=1e-6):
    """
    Computes a robust manual LDA transformation using the generalized Rayleigh
    quotient. LDA searches directions w maximizing:

        J(w) = (w^T S_B w) / (w^T S_W w)

    where S_B is the between-class scatter matrix and S_W is the within-class
    scatter matrix. The implementation uses vectorized scatter matrices,
    regularizes S_W, and applies the Moore-Penrose pseudoinverse.
    """
    X_array = np.asarray(X_array, dtype=float)
    y_array = np.asarray(y_array)
    n_samples, n_features = X_array.shape
    classes = np.unique(y_array)

    global_mean = X_array.mean(axis=0)
    S_W = np.zeros((n_features, n_features))
    S_B = np.zeros((n_features, n_features))
    class_means = {}

    for cls in classes:
        X_cls = X_array[y_array == cls]
        mean_cls = X_cls.mean(axis=0)
        class_means[int(cls)] = mean_cls
        centered = X_cls - mean_cls
        S_W += centered.T @ centered
        mean_diff = (mean_cls - global_mean).reshape(n_features, 1)
        S_B += X_cls.shape[0] * (mean_diff @ mean_diff.T)

    if S_W.shape != (n_features, n_features) or S_B.shape != (n_features, n_features):
        raise ValueError("Scatter matrices have invalid dimensions.")

    S_W_reg = S_W + regularization * np.eye(n_features)
    discriminant_matrix = np.linalg.pinv(S_W_reg) @ S_B
    eigenvalues, eigenvectors = np.linalg.eig(discriminant_matrix)

    eigenvalues = np.real_if_close(eigenvalues, tol=1000).real
    eigenvectors = np.real_if_close(eigenvectors, tol=1000).real
    order = np.argsort(np.abs(eigenvalues))[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    W = eigenvectors[:, :n_components]

    for col in range(W.shape[1]):
        norm = np.linalg.norm(W[:, col])
        if norm > 0:
            W[:, col] /= norm

    positive_eigenvalues = np.maximum(eigenvalues, 0)
    if positive_eigenvalues.sum() > 0:
        explained_ratio = positive_eigenvalues / positive_eigenvalues.sum()
    else:
        explained_ratio = np.zeros_like(positive_eigenvalues)

    return {
        "S_W": S_W,
        "S_B": S_B,
        "S_W_regularized": S_W_reg,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "W": W,
        "explained_ratio": explained_ratio,
        "class_means": class_means,
    }


def transform_manual_lda(X_array, W):
    """Projects an array onto the manual LDA transformation matrix."""
    return np.asarray(X_array, dtype=float) @ W

# =============================================================================
# 7. PROJECTION FIGURES
# =============================================================================


def add_confidence_ellipse(ax, x, y, color, n_std=CONFIDENCE_ELLIPSE_STD):
    """Adds an approximate covariance ellipse to a 2D scatter plot."""
    if len(x) < 3:
        return
    covariance = np.cov(x, y)
    if np.any(np.isnan(covariance)) or covariance.shape != (2, 2):
        return
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2 * n_std * np.sqrt(np.maximum(eigenvalues, 0))
    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=angle,
        edgecolor=color,
        facecolor="none",
        linewidth=2,
        linestyle="--",
        alpha=0.9,
    )
    ax.add_patch(ellipse)


def plot_projection_2d(X_2d, y_array, class_names, title, filename, registry):
    """Plots two-dimensional projections with class labels and ellipses."""
    X_2d = np.asarray(X_2d)
    y_array = np.asarray(y_array)
    fig, ax = plt.subplots(figsize=(9, 7))
    for class_id, class_name in enumerate(class_names):
        mask = y_array == class_id
        color = COLOR_PALETTE[class_id % len(COLOR_PALETTE)]
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            label=str(class_name),
            alpha=0.75,
            edgecolor="black",
            linewidth=0.6,
            color=color,
        )
        add_confidence_ellipse(ax, X_2d[mask, 0], X_2d[mask, 1], color=color)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.legend(title="Wine class")
    ax.grid(True, alpha=0.35)
    save_figure(fig, filename, SECTION_52_DIR, registry)

# =============================================================================
# 8. MODELING PIPELINES AND EVALUATION
# =============================================================================


def build_model_pipelines(n_features):
    """Builds original, LDA, PCA, PCA+LDA, and direct LDA pipelines."""
    classifiers = {
        "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "LogisticRegression": LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
        "GaussianNaiveBayes": GaussianNB(),
    }

    pipelines = {}
    pca_pre_components = min(5, n_features)
    for clf_name, clf in classifiers.items():
        pipelines[f"Original_Standardized__{clf_name}"] = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clone(clf)),
        ])
        pipelines[f"LDA_2D__{clf_name}"] = Pipeline([
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(n_components=2)),
            ("clf", clone(clf)),
        ])
        pipelines[f"PCA_2D__{clf_name}"] = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=2, random_state=RANDOM_STATE)),
            ("clf", clone(clf)),
        ])
        pipelines[f"PCA_{pca_pre_components}D_LDA_2D__{clf_name}"] = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_pre_components, random_state=RANDOM_STATE)),
            ("lda", LinearDiscriminantAnalysis(n_components=2)),
            ("clf", clone(clf)),
        ])

    pipelines["Direct_LDA_Classifier"] = Pipeline([
        ("scaler", StandardScaler()),
        ("lda_classifier", LinearDiscriminantAnalysis()),
    ])
    return pipelines


def evaluate_cross_validation(pipelines, X_df, y_array):
    """Evaluates all pipelines using stratified cross-validation."""
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }
    rows = []
    for model_name, pipeline in pipelines.items():
        print(f"Cross-validating: {model_name}")
        try:
            scores = cross_validate(
                pipeline,
                X_df,
                y_array,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                return_train_score=True,
            )
            rows.append({
                "model": model_name,
                "accuracy_mean": np.mean(scores["test_accuracy"]),
                "accuracy_std": np.std(scores["test_accuracy"]),
                "precision_macro_mean": np.mean(scores["test_precision_macro"]),
                "precision_macro_std": np.std(scores["test_precision_macro"]),
                "recall_macro_mean": np.mean(scores["test_recall_macro"]),
                "recall_macro_std": np.std(scores["test_recall_macro"]),
                "f1_macro_mean": np.mean(scores["test_f1_macro"]),
                "f1_macro_std": np.std(scores["test_f1_macro"]),
                "train_f1_macro_mean": np.mean(scores["train_f1_macro"]),
                "status": "ok",
                "error": "",
            })
        except Exception as exc:
            rows.append({
                "model": model_name,
                "accuracy_mean": np.nan,
                "accuracy_std": np.nan,
                "precision_macro_mean": np.nan,
                "precision_macro_std": np.nan,
                "recall_macro_mean": np.nan,
                "recall_macro_std": np.nan,
                "f1_macro_mean": np.nan,
                "f1_macro_std": np.nan,
                "train_f1_macro_mean": np.nan,
                "status": "error",
                "error": str(exc),
            })
    return pd.DataFrame(rows).sort_values("f1_macro_mean", ascending=False, na_position="last")


def evaluate_holdout(pipelines, X_train, X_test, y_train, y_test):
    """Fits pipelines on training data and evaluates them on held-out data."""
    rows = []
    fitted_models = {}
    for model_name, pipeline in pipelines.items():
        print(f"Holdout evaluation: {model_name}")
        try:
            model = clone(pipeline)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            rows.append({
                "model": model_name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
                "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
                "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
                "status": "ok",
                "error": "",
            })
            fitted_models[model_name] = model
        except Exception as exc:
            rows.append({
                "model": model_name,
                "accuracy": np.nan,
                "precision_macro": np.nan,
                "recall_macro": np.nan,
                "f1_macro": np.nan,
                "status": "error",
                "error": str(exc),
            })
    return pd.DataFrame(rows).sort_values("f1_macro", ascending=False, na_position="last"), fitted_models


def model_scores(model, X_test):
    """Obtains probability or decision scores for ROC and precision-recall analysis."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T
        return scores
    return None


def plot_confusion_matrix(model, X_test, y_test, class_names, model_name, registry):
    """Plots and returns the normalized confusion matrix."""
    y_pred = model.predict(X_test)
    matrix = confusion_matrix(y_test, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    display.plot(cmap="Blues", values_format=".2f", ax=ax, colorbar=True)
    ax.set_title(f"Normalized confusion matrix\n{model_name}", fontsize=13, fontweight="bold")
    save_figure(fig, f"04_normalized_confusion_matrix_{safe_filename(model_name)}.png", SECTION_53_DIR, registry)
    return pd.DataFrame(matrix, index=[f"actual_{c}" for c in class_names], columns=[f"predicted_{c}" for c in class_names])


def plot_multiclass_roc(model, X_test, y_test, class_names, model_name, registry):
    """Plots one-vs-rest ROC curves and computes macro/micro AUC."""
    scores = model_scores(model, X_test)
    if scores is None:
        return pd.DataFrame([{"model": model_name, "auc_macro": np.nan, "auc_micro": np.nan, "note": "No scores available."}])
    y_bin = label_binarize(y_test, classes=np.arange(len(class_names)))
    try:
        auc_macro = roc_auc_score(y_bin, scores, average="macro", multi_class="ovr")
        auc_micro = roc_auc_score(y_bin, scores, average="micro", multi_class="ovr")
    except Exception:
        auc_macro, auc_micro = np.nan, np.nan
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], scores[:, i])
        class_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"{class_name} | AUC = {class_auc:.3f}")
    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), scores.ravel())
    auc_micro_curve = auc(fpr_micro, tpr_micro)
    ax.plot(fpr_micro, tpr_micro, linestyle="--", linewidth=2.5, label=f"micro-average | AUC = {auc_micro_curve:.3f}")
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray")
    ax.set_title(f"Multiclass ROC curves\n{model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.35)
    save_figure(fig, f"05_multiclass_roc_curves_{safe_filename(model_name)}.png", SECTION_53_DIR, registry)
    return pd.DataFrame([{"model": model_name, "auc_macro": auc_macro, "auc_micro": auc_micro, "note": "ROC curves generated."}])


def plot_multiclass_precision_recall(model, X_test, y_test, class_names, model_name, registry):
    """Plots multiclass precision-recall curves and average precision values."""
    scores = model_scores(model, X_test)
    if scores is None:
        return pd.DataFrame([{"model": model_name, "average_precision_macro": np.nan, "average_precision_micro": np.nan, "note": "No scores available."}])
    y_bin = label_binarize(y_test, classes=np.arange(len(class_names)))
    ap_macro = average_precision_score(y_bin, scores, average="macro")
    ap_micro = average_precision_score(y_bin, scores, average="micro")
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, class_name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], scores[:, i])
        ap_class = average_precision_score(y_bin[:, i], scores[:, i])
        ax.plot(recall, precision, linewidth=2, label=f"{class_name} | AP = {ap_class:.3f}")
    precision_micro, recall_micro, _ = precision_recall_curve(y_bin.ravel(), scores.ravel())
    ax.plot(recall_micro, precision_micro, linestyle="--", linewidth=2.5, label=f"micro-average | AP = {ap_micro:.3f}")
    ax.set_title(f"Multiclass precision-recall curves\n{model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.35)
    save_figure(fig, f"06_multiclass_precision_recall_curves_{safe_filename(model_name)}.png", SECTION_53_DIR, registry)
    return pd.DataFrame([{"model": model_name, "average_precision_macro": ap_macro, "average_precision_micro": ap_micro, "note": "Precision-recall curves generated."}])

# =============================================================================
# 9. HYPERPARAMETER OPTIMIZATION AND PRUNING
# =============================================================================


def grid_search_random_forest(X_train, y_train):
    """Optimizes an LDA+RandomForest pipeline with GridSearchCV."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(n_components=2)),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    grid = {
        "rf__n_estimators": [100, 200],
        "rf__max_depth": [None, 3, 5],
        "rf__min_samples_split": [2, 4],
        "rf__max_features": ["sqrt", None],
    }
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=-1, return_train_score=True)
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    summary = pd.DataFrame([{
        "method": "GridSearchCV",
        "best_cv_f1_macro": search.best_score_,
        "best_parameters": json.dumps(search.best_params_),
        "elapsed_seconds": elapsed,
    }])
    return search, results, summary


def randomized_search_random_forest(X_train, y_train):
    """Optimizes an LDA+RandomForest pipeline with RandomizedSearchCV."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(n_components=2)),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    distributions = {
        "rf__n_estimators": randint(100, 501),
        "rf__max_depth": [None, 2, 3, 4, 5, 6, 8, 10],
        "rf__min_samples_split": randint(2, 9),
        "rf__min_samples_leaf": randint(1, 6),
        "rf__max_features": ["sqrt", "log2", None],
        "rf__bootstrap": [True, False],
    }
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        pipeline,
        distributions,
        n_iter=30,
        scoring="f1_macro",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=True,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    summary = pd.DataFrame([{
        "method": "RandomizedSearchCV",
        "best_cv_f1_macro": search.best_score_,
        "best_parameters": json.dumps(search.best_params_),
        "elapsed_seconds": elapsed,
    }])
    return search, results, summary


def prune_decision_tree_with_lda(X_train, X_test, y_train, y_test, registry):
    """Uses cost-complexity pruning for a Decision Tree over an LDA space."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    lda = LinearDiscriminantAnalysis(n_components=2)
    X_train_lda = lda.fit_transform(X_train_scaled, y_train)
    base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    path = base_tree.cost_complexity_pruning_path(X_train_lda, y_train)
    alphas = np.unique(path.ccp_alphas)
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for alpha in alphas:
        tree = DecisionTreeClassifier(random_state=RANDOM_STATE, ccp_alpha=alpha)
        scores = cross_validate(tree, X_train_lda, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        rows.append({
            "ccp_alpha": alpha,
            "f1_macro_cv_mean": np.mean(scores["test_score"]),
            "f1_macro_cv_std": np.std(scores["test_score"]),
        })
    pruning_table = pd.DataFrame(rows).sort_values("f1_macro_cv_mean", ascending=False)
    best_alpha = pruning_table.iloc[0]["ccp_alpha"]
    final_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(n_components=2)),
        ("tree", DecisionTreeClassifier(random_state=RANDOM_STATE, ccp_alpha=best_alpha)),
    ])
    final_pipeline.fit(X_train, y_train)
    y_pred = final_pipeline.predict(X_test)
    evaluation = pd.DataFrame([{
        "model": "LDA_2D__PrunedDecisionTree",
        "best_ccp_alpha": best_alpha,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(pruning_table["ccp_alpha"], pruning_table["f1_macro_cv_mean"], yerr=pruning_table["f1_macro_cv_std"], marker="o", linestyle="-", capsize=4)
    ax.set_title("Cost-complexity pruning of the Decision Tree", fontsize=14, fontweight="bold")
    ax.set_xlabel("ccp_alpha")
    ax.set_ylabel("Mean macro F1 in cross-validation")
    ax.grid(True, alpha=0.35)
    save_figure(fig, "07_decision_tree_pruning_ccp_alpha.png", SECTION_53_DIR, registry)
    return final_pipeline, pruning_table, evaluation

# =============================================================================
# 10. INTERPRETABILITY
# =============================================================================


def random_forest_importance(X_train, X_test, y_train, y_test, feature_names, registry):
    """Computes internal and permutation-based Random Forest importances."""
    rf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    impurity_importance = pd.DataFrame({
        "feature": feature_names,
        "random_forest_importance": rf.feature_importances_,
    }).sort_values("random_forest_importance", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=impurity_importance, x="random_forest_importance", y="feature", palette="viridis", ax=ax)
    ax.set_title("Random Forest feature importance", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Chemical feature")
    save_figure(fig, "08_random_forest_feature_importance.png", SECTION_53_DIR, registry)

    permutation = permutation_importance(rf, X_test, y_test, n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1)
    permutation_importance_df = pd.DataFrame({
        "feature": feature_names,
        "permutation_importance_mean": permutation.importances_mean,
        "permutation_importance_std": permutation.importances_std,
    }).sort_values("permutation_importance_mean", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(permutation_importance_df["feature"], permutation_importance_df["permutation_importance_mean"], xerr=permutation_importance_df["permutation_importance_std"])
    ax.invert_yaxis()
    ax.set_title("Permutation importance on the test set", fontsize=14, fontweight="bold")
    ax.set_xlabel("Average performance decrease")
    ax.set_ylabel("Chemical feature")
    save_figure(fig, "09_permutation_feature_importance.png", SECTION_53_DIR, registry)
    return rf, impurity_importance, permutation_importance_df


def lda_coefficients_and_loadings(X_train, y_train, feature_names, class_names, registry):
    """Fits direct LDA and visualizes coefficients and discriminant loadings."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_scaled, y_train)

    coefficients = pd.DataFrame(lda.coef_, columns=feature_names, index=[f"coef_{name}" for name in class_names])
    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(coefficients, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
    ax.set_title("LDA discriminant coefficients by class", fontsize=14, fontweight="bold")
    ax.set_xlabel("Chemical feature")
    ax.set_ylabel("Class coefficient vector")
    save_figure(fig, "10_lda_discriminant_coefficients.png", SECTION_53_DIR, registry)

    n_components_available = min(2, lda.scalings_.shape[1])
    loadings = pd.DataFrame(
        lda.scalings_[:, :n_components_available],
        index=feature_names,
        columns=[f"LD{i + 1}" for i in range(n_components_available)],
    )
    loadings_ordered = loadings.copy()
    loadings_ordered["total_magnitude"] = np.sqrt((loadings_ordered ** 2).sum(axis=1))
    loadings_ordered = loadings_ordered.sort_values("total_magnitude", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 7))
    loadings_ordered[["LD1", "LD2"]].plot(kind="barh", ax=ax)
    ax.invert_yaxis()
    ax.set_title("LDA loadings for LD1 and LD2", fontsize=14, fontweight="bold")
    ax.set_xlabel("Discriminant loading")
    ax.set_ylabel("Chemical feature")
    ax.grid(True, alpha=0.35)
    save_figure(fig, "11_lda_discriminant_loadings.png", SECTION_53_DIR, registry)
    return coefficients, loadings

# =============================================================================
# 11. REPORTING AND ARCHIVING
# =============================================================================


def generate_html_report(table_registry, figure_registry, excel_path):
    """Generates a compact HTML report that lists the empirical outputs."""
    report_path = REPORT_DIR / "automatic_LDA_wine_framework_report.html"
    table_sections = []
    for name, payload in table_registry.items():
        table_sections.append(f"<section><h2>{name}</h2><p><em>Section folder: {payload['section']}</em></p>{dataframe_to_html(payload['dataframe'])}</section>")
    figure_sections = []
    for fig_path in figure_registry:
        relative = fig_path.relative_to(ROOT_OUTPUT_DIR).as_posix()
        figure_sections.append(f"<section><h2>{fig_path.stem}</h2><img src='../{relative}' alt='{fig_path.stem}'></section>")
    improvements_html = "".join([f"<li><strong>{idx:02d}.</strong> {text}</li>" for idx, text in IMPROVEMENTS_APPLIED.items()])
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Automatic LDA Wine Framework Report</title>
<style>
body {{ font-family: 'Times New Roman', serif; margin: 40px; color: #222; line-height: 1.45; }}
h1 {{ color: #2b2b2b; border-bottom: 3px solid #6b2d90; padding-bottom: 8px; }}
h2 {{ color: #4b0f6b; margin-top: 28px; }}
img {{ max-width: 100%; display: block; margin: 12px auto; border: 1px solid #ddd; }}
.academic-table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
.academic-table th {{ background: #6b2d90; color: white; padding: 6px; border: 1px solid #aaa; }}
.academic-table td {{ padding: 5px; border: 1px solid #ccc; }}
.note {{ background: #f7f2fb; border-left: 5px solid #6b2d90; padding: 12px; }}
</style>
</head>
<body>
<h1>Automatic LDA Wine Framework Report</h1>
<div class="note">
<p>This report summarizes the reproducible computational outputs generated by the robust LDA Wine framework. The complete Excel workbook is located at: <strong>{excel_path}</strong>.</p>
</div>
<h2>Forty methodological improvements</h2>
<ol>{improvements_html}</ol>
<h2>Tables</h2>
{''.join(table_sections)}
<h2>Figures</h2>
{''.join(figure_sections)}
</body>
</html>
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path


def create_results_zip():
    """Creates a ZIP archive with all generated result folders."""
    zip_path = ROOT_OUTPUT_DIR.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in ROOT_OUTPUT_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(ROOT_OUTPUT_DIR.parent))
    return zip_path

# =============================================================================
# 12. MAIN WORKFLOW
# =============================================================================


def main():
    print("=" * 90)
    print("ROBUST LDA WINE REPRODUCIBLE FRAMEWORK")
    print("=" * 90)

    figure_registry = []
    table_registry = {}

    # -------------------------------------------------------------------------
    # 12.1 Dataset loading and basic tables
    # -------------------------------------------------------------------------
    wine = load_wine()
    feature_names = list(wine.feature_names)
    class_names = [str(name) for name in wine.target_names]
    X = pd.DataFrame(wine.data, columns=feature_names)
    y = pd.Series(wine.target, name="class_id")
    class_labels = pd.Series(pd.Categorical.from_codes(wine.target, wine.target_names), name="class")
    df = X.copy()
    df["class_id"] = y
    df["class"] = class_labels

    improvements_table = pd.DataFrame([{"number": k, "improvement": v} for k, v in IMPROVEMENTS_APPLIED.items()])
    save_table(improvements_table, "methodological_improvements_applied", SECTION_51_DIR, table_registry)

    dataset_summary = pd.DataFrame([{
        "dataset": "Wine dataset from scikit-learn",
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_classes": len(class_names),
        "class_names": ", ".join(class_names),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_splits": CV_SPLITS,
    }])
    save_table(dataset_summary, "dataset_summary", SECTION_51_DIR, table_registry)

    variable_info = pd.DataFrame({
        "feature": X.columns,
        "dtype": [str(dtype) for dtype in X.dtypes],
        "missing_values": X.isna().sum().values,
        "unique_values": X.nunique().values,
        "mean": X.mean().values,
        "standard_deviation": X.std().values,
        "minimum": X.min().values,
        "maximum": X.max().values,
    })
    save_table(variable_info, "feature_information", SECTION_51_DIR, table_registry)

    class_distribution = df["class"].value_counts().rename_axis("class").reset_index(name="frequency")
    class_distribution["percentage"] = 100 * class_distribution["frequency"] / class_distribution["frequency"].sum()
    save_table(class_distribution, "class_distribution", SECTION_51_DIR, table_registry)
    save_table(X.describe().T, "descriptive_statistics", SECTION_51_DIR, table_registry)

    # -------------------------------------------------------------------------
    # 12.2 Exploratory plots and statistical diagnostics
    # -------------------------------------------------------------------------
    correlations = plot_exploratory_figures(df, X, feature_names, figure_registry)
    save_table(correlations, "correlation_matrix", SECTION_51_DIR, table_registry)
    save_table(detect_outliers(X), "outlier_diagnostics", SECTION_51_DIR, table_registry)
    save_table(shapiro_by_class(df, feature_names, class_names), "shapiro_wilk_by_class", SECTION_51_DIR, table_registry)
    save_table(box_m_test(X.values, y.values), "box_m_covariance_diagnostic", SECTION_51_DIR, table_registry)

    # -------------------------------------------------------------------------
    # 12.3 Leakage-safe train-test split
    # -------------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y.values,
        test_size=TEST_SIZE,
        stratify=y.values,
        random_state=RANDOM_STATE,
    )
    split_info = pd.DataFrame([{
        "n_train": X_train.shape[0],
        "n_test": X_test.shape[0],
        "test_size": TEST_SIZE,
        "stratified": True,
        "random_state": RANDOM_STATE,
    }])
    save_table(split_info, "train_test_split_information", SECTION_51_DIR, table_registry)

    # -------------------------------------------------------------------------
    # 12.4 Manual LDA and projection analyses
    # -------------------------------------------------------------------------
    scaler_manual = StandardScaler()
    X_train_scaled = scaler_manual.fit_transform(X_train)
    X_all_scaled = scaler_manual.transform(X)
    manual_lda = robust_manual_lda(X_train_scaled, y_train, n_components=2, regularization=1e-6)
    X_manual_lda_all = transform_manual_lda(X_all_scaled, manual_lda["W"])
    eigen_table = pd.DataFrame({
        "eigenvalue": manual_lda["eigenvalues"],
        "explained_ratio": manual_lda["explained_ratio"],
    })
    save_table(eigen_table, "manual_lda_eigenvalues_explained_ratio", SECTION_52_DIR, table_registry)
    save_table(pd.DataFrame(manual_lda["S_W"]), "manual_lda_within_class_scatter_matrix", SECTION_52_DIR, table_registry)
    save_table(pd.DataFrame(manual_lda["S_B"]), "manual_lda_between_class_scatter_matrix", SECTION_52_DIR, table_registry)
    plot_projection_2d(
        X_manual_lda_all,
        y.values,
        class_names,
        "Manual robust LDA projection fitted only on training data",
        "12_manual_robust_lda_projection.png",
        figure_registry,
    )

    # LDA with scikit-learn
    lda_visual = Pipeline([
        ("scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(n_components=2)),
    ])
    lda_visual.fit(X_train, y_train)
    X_lda_all = lda_visual.transform(X)
    lda_model = lda_visual.named_steps["lda"]
    lda_variance = pd.DataFrame({
        "component": [f"LD{i + 1}" for i in range(len(lda_model.explained_variance_ratio_))],
        "explained_ratio": lda_model.explained_variance_ratio_,
    })
    save_table(lda_variance, "sklearn_lda_explained_variance", SECTION_52_DIR, table_registry)
    plot_projection_2d(X_lda_all, y.values, class_names, "scikit-learn LDA projection fitted only on training data", "13_sklearn_lda_projection.png", figure_registry)

    # PCA
    pca_visual = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=2, random_state=RANDOM_STATE)),
    ])
    pca_visual.fit(X_train, y_train)
    X_pca_all = pca_visual.transform(X)
    pca_model = pca_visual.named_steps["pca"]
    pca_variance = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(pca_model.explained_variance_ratio_))],
        "explained_ratio": pca_model.explained_variance_ratio_,
    })
    save_table(pca_variance, "pca_explained_variance", SECTION_52_DIR, table_registry)
    plot_projection_2d(X_pca_all, y.values, class_names, "PCA projection fitted only on training data", "14_pca_projection.png", figure_registry)

    # PCA + LDA
    pca_components = min(5, X.shape[1])
    pca_lda_visual = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)),
        ("lda", LinearDiscriminantAnalysis(n_components=2)),
    ])
    pca_lda_visual.fit(X_train, y_train)
    X_pca_lda_all = pca_lda_visual.transform(X)
    plot_projection_2d(X_pca_lda_all, y.values, class_names, f"PCA {pca_components}D followed by LDA 2D projection", "15_pca_plus_lda_projection.png", figure_registry)

    # -------------------------------------------------------------------------
    # 12.5 Model comparison
    # -------------------------------------------------------------------------
    pipelines = build_model_pipelines(n_features=X.shape[1])
    cv_results = evaluate_cross_validation(pipelines, X, y.values)
    save_table(cv_results, "stratified_cross_validation_results", SECTION_53_DIR, table_registry)
    holdout_results, fitted_models = evaluate_holdout(pipelines, X_train, X_test, y_train, y_test)
    save_table(holdout_results, "holdout_test_results", SECTION_53_DIR, table_registry)

    best_model_name = holdout_results.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    y_pred_best = best_model.predict(X_test)
    report = pd.DataFrame(classification_report(y_test, y_pred_best, target_names=class_names, output_dict=True, zero_division=0)).T
    save_table(report, "classification_report_best_model", SECTION_53_DIR, table_registry)

    confusion_df = plot_confusion_matrix(best_model, X_test, y_test, class_names, best_model_name, figure_registry)
    save_table(confusion_df, "normalized_confusion_matrix_best_model", SECTION_53_DIR, table_registry)
    roc_df = plot_multiclass_roc(best_model, X_test, y_test, class_names, best_model_name, figure_registry)
    save_table(roc_df, "roc_auc_best_model", SECTION_53_DIR, table_registry)
    pr_df = plot_multiclass_precision_recall(best_model, X_test, y_test, class_names, best_model_name, figure_registry)
    save_table(pr_df, "precision_recall_best_model", SECTION_53_DIR, table_registry)

    # -------------------------------------------------------------------------
    # 12.6 Hyperparameter optimization and pruning
    # -------------------------------------------------------------------------
    grid_search, grid_results, grid_summary = grid_search_random_forest(X_train, y_train)
    random_search, random_results, random_summary = randomized_search_random_forest(X_train, y_train)
    save_table(grid_results.head(20), "gridsearch_random_forest_top_results", SECTION_53_DIR, table_registry)
    save_table(grid_summary, "gridsearch_random_forest_summary", SECTION_53_DIR, table_registry)
    save_table(random_results.head(20), "randomizedsearch_random_forest_top_results", SECTION_53_DIR, table_registry)
    save_table(random_summary, "randomizedsearch_random_forest_summary", SECTION_53_DIR, table_registry)

    optimized_rows = []
    for name, model in {
        "GridSearchCV_LDA_RandomForest": grid_search.best_estimator_,
        "RandomizedSearchCV_LDA_RandomForest": random_search.best_estimator_,
    }.items():
        y_pred = model.predict(X_test)
        optimized_rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        })
    save_table(pd.DataFrame(optimized_rows), "optimized_model_holdout_results", SECTION_53_DIR, table_registry)

    pruned_tree, pruning_table, pruning_evaluation = prune_decision_tree_with_lda(X_train, X_test, y_train, y_test, figure_registry)
    save_table(pruning_table, "decision_tree_pruning_path", SECTION_53_DIR, table_registry)
    save_table(pruning_evaluation, "pruned_decision_tree_evaluation", SECTION_53_DIR, table_registry)

    # -------------------------------------------------------------------------
    # 12.7 Interpretability
    # -------------------------------------------------------------------------
    _, rf_importance, perm_importance = random_forest_importance(X_train, X_test, y_train, y_test, feature_names, figure_registry)
    save_table(rf_importance, "random_forest_feature_importance", SECTION_53_DIR, table_registry)
    save_table(perm_importance, "permutation_feature_importance", SECTION_53_DIR, table_registry)
    coefficients, loadings = lda_coefficients_and_loadings(X_train, y_train, feature_names, class_names, figure_registry)
    save_table(coefficients, "lda_discriminant_coefficients", SECTION_53_DIR, table_registry)
    save_table(loadings, "lda_discriminant_loadings", SECTION_53_DIR, table_registry)

    # -------------------------------------------------------------------------
    # 12.8 Export workbook, report, and ZIP
    # -------------------------------------------------------------------------
    excel_path = export_excel_workbook(table_registry)
    report_path = generate_html_report(table_registry, figure_registry, excel_path)
    zip_path = create_results_zip()

    print("=" * 90)
    print("ANALYSIS COMPLETED")
    print(f"Main output directory: {ROOT_OUTPUT_DIR}")
    print(f"Excel workbook: {excel_path}")
    print(f"HTML report: {report_path}")
    print(f"Results ZIP: {zip_path}")
    print("Best model according to holdout macro F1:")
    print(holdout_results.head(1).to_string(index=False))
    print("=" * 90)

    return ROOT_OUTPUT_DIR, excel_path, report_path, zip_path


if __name__ == "__main__":
    main()
