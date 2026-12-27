"""
Student Performance Prediction System - Training & Analysis Pipeline
--------------------------------------------------------------------
This script:
1. Loads the StudentPerformanceFactors.csv dataset using Pandas.
2. Performs Exploratory Data Analysis (EDA).
3. Cleans missing values, duplicate records, and out-of-range scores.
4. Generates and saves data visualizations with Matplotlib & Seaborn.
5. Preprocesses numerical and categorical features with a Pipeline.
6. Trains Linear Regression, Random Forest Regressor, and Gradient Boosting Regressor.
7. Evaluates all models using MAE, MSE, and R2 Score.
8. Selects the best-performing model and saves it with Joblib.
"""

from pathlib import Path

# Use a non-interactive backend so plots save cleanly without popping up windows
import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 1. File Paths & Visual Style
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "StudentPerformanceFactors.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
TARGET_COLUMN = "Exam_Score"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load the CSV dataset into a Pandas DataFrame."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
    return pd.read_csv(csv_path)


def perform_eda(df: pd.DataFrame) -> None:
    """Print essential Exploratory Data Analysis (EDA) details."""
    print("\n" + "=" * 70)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)

    print("\n1. First 5 Rows of the Dataset:")
    print(df.head().to_string())

    print(f"\n2. Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")

    print("\n3. Column Names:")
    print(list(df.columns))

    print("\n4. Data Types:")
    print(df.dtypes.to_string())

    print("\n5. Missing Values per Column:")
    missing = df.isnull().sum()
    missing_summary = pd.DataFrame(
        {"Missing_Count": missing, "Missing_Percent": (missing / len(df) * 100).round(2)}
    )
    print(missing_summary[missing_summary["Missing_Count"] > 0].to_string() or "No missing values found.")

    duplicates = df.duplicated().sum()
    print(f"\n6. Duplicate Records: {duplicates}")

    print("\n7. Statistical Summary (Numerical Columns):")
    print(df.describe().round(2).to_string())


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a copy of the dataset without modifying the original CSV file."""
    print("\n" + "=" * 70)
    print("DATA CLEANING")
    print("=" * 70)

    cleaned = df.copy()

    # Remove duplicate rows
    before_dups = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    removed_dups = before_dups - len(cleaned)
    print(f"- Duplicate rows removed: {removed_dups}")

    # Trim accidental leading/trailing spaces in text columns
    cat_cols = cleaned.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for col in cat_cols:
        cleaned[col] = cleaned[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    # Fill missing numerical values with the median
    num_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        missing_count = cleaned[col].isnull().sum()
        if missing_count > 0:
            median_value = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_value)
            print(f"- Filled {missing_count} missing values in '{col}' with median ({median_value})")

    # Fill missing categorical values with the most frequent value (mode)
    for col in cat_cols:
        missing_count = cleaned[col].isnull().sum()
        if missing_count > 0:
            mode_value = cleaned[col].mode()[0]
            cleaned[col] = cleaned[col].fillna(mode_value)
            print(f"- Filled {missing_count} missing values in '{col}' with mode ('{mode_value}')")

    # Keep Exam_Score within the valid exam range of 0 to 100
    over_100 = (cleaned[TARGET_COLUMN] > 100).sum()
    if over_100 > 0:
        print(f"- Capped {over_100} record(s) with '{TARGET_COLUMN}' > 100 to 100")
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].clip(lower=0, upper=100)

    print(f"- Remaining missing values: {cleaned.isnull().sum().sum()}")
    print(f"- Cleaned dataset shape: {cleaned.shape[0]} rows x {cleaned.shape[1]} columns")
    return cleaned


def create_visualizations(df: pd.DataFrame) -> None:
    """Create and save EDA visualizations using Matplotlib and Seaborn."""
    print("\n" + "=" * 70)
    print("GENERATING DATA VISUALIZATIONS")
    print("=" * 70)

    # 1. Distribution of Target Variable (Exam_Score)
    plt.figure(figsize=(8, 5))
    sns.histplot(df[TARGET_COLUMN], kde=True, bins=25, color="#2563EB")
    plt.title("Distribution of Student Exam Scores", fontsize=14, fontweight="bold")
    plt.xlabel("Exam Score")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "exam_score_distribution.png", dpi=150)
    plt.close()

    # 2. Correlation Heatmap (Numerical Features)
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(9, 6))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        center=0,
    )
    plt.title("Correlation Heatmap of Numerical Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # 3. Hours Studied vs Exam Score
    plt.figure(figsize=(8, 5))
    sns.regplot(
        data=df,
        x="Hours_Studied",
        y=TARGET_COLUMN,
        scatter_kws={"alpha": 0.35, "s": 20, "color": "#0EA5E9"},
        line_kws={"color": "#DC2626", "linewidth": 2},
    )
    plt.title("Hours Studied vs Exam Score", fontsize=14, fontweight="bold")
    plt.xlabel("Hours Studied (per week)")
    plt.ylabel("Exam Score")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "study_hours_vs_exam_score.png", dpi=150)
    plt.close()

    # 4. Attendance vs Exam Score
    plt.figure(figsize=(8, 5))
    sns.regplot(
        data=df,
        x="Attendance",
        y=TARGET_COLUMN,
        scatter_kws={"alpha": 0.35, "s": 20, "color": "#10B981"},
        line_kws={"color": "#DC2626", "linewidth": 2},
    )
    plt.title("Attendance vs Exam Score", fontsize=14, fontweight="bold")
    plt.xlabel("Attendance (%)")
    plt.ylabel("Exam Score")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "attendance_vs_exam_score.png", dpi=150)
    plt.close()

    # 5. Box plots for key categorical features
    key_cats = [
        ("Parental_Involvement", ["Low", "Medium", "High"]),
        ("Access_to_Resources", ["Low", "Medium", "High"]),
        ("Motivation_Level", ["Low", "Medium", "High"]),
        ("Internet_Access", ["No", "Yes"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, order) in zip(axes.flatten(), key_cats):
        sns.boxplot(data=df, x=col, y=TARGET_COLUMN, order=order, hue=col, legend=False, ax=ax)
        ax.set_title(f"Exam Score by {col.replace('_', ' ')}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col.replace("_", " "))
        ax.set_ylabel("Exam Score")
    plt.suptitle("Impact of Key Categorical Factors on Exam Score", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "categorical_boxplots.png", dpi=150)
    plt.close()

    print(f"- Saved EDA charts to: {OUTPUTS_DIR}")


def build_preprocessor(numerical_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Create a preprocessing pipeline for numerical and categorical columns."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def save_model_evaluation_plots(
    results_df: pd.DataFrame,
    y_test: pd.Series,
    best_predictions: np.ndarray,
    best_model_name: str,
) -> None:
    """Save model comparison and Actual vs Predicted plots."""
    # Model Comparison (R2 Score & MAE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.barplot(
        data=results_df,
        x="Model",
        y="R2_Score",
        hue="Model",
        legend=False,
        palette="viridis",
        ax=axes[0],
    )
    axes[0].set_title("Model Comparison - R2 Score (Higher is Better)", fontweight="bold")
    axes[0].set_ylabel("R2 Score")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=15)
    for p in axes[0].patches:
        axes[0].annotate(
            f"{p.get_height():.3f}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    sns.barplot(
        data=results_df,
        x="Model",
        y="MAE",
        hue="Model",
        legend=False,
        palette="magma",
        ax=axes[1],
    )
    axes[1].set_title("Model Comparison - MAE (Lower is Better)", fontweight="bold")
    axes[1].set_ylabel("Mean Absolute Error")
    axes[1].tick_params(axis="x", rotation=15)
    for p in axes[1].patches:
        axes[1].annotate(
            f"{p.get_height():.3f}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # Actual vs Predicted scatter plot for the best model
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_predictions, alpha=0.45, s=22, color="#2563EB", label="Predictions")
    min_val = min(y_test.min(), best_predictions.min())
    max_val = max(y_test.max(), best_predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], color="#DC2626", linestyle="--", linewidth=2, label="Ideal Fit")
    plt.title(f"Actual vs Predicted Exam Scores ({best_model_name})", fontsize=13, fontweight="bold")
    plt.xlabel("Actual Exam Score")
    plt.ylabel("Predicted Exam Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()


def train_and_evaluate(df: pd.DataFrame) -> None:
    """Split data, train models, evaluate metrics, select and save the best model."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    print("\n" + "=" * 70)
    print("PREPROCESSING & TRAIN/TEST SPLIT")
    print("=" * 70)
    print(f"- Target column: {TARGET_COLUMN}")
    print(f"- Numerical features ({len(numerical_features)}): {numerical_features}")
    print(f"- Categorical features ({len(categorical_features)}): {categorical_features}")

    # 80% training set, 20% testing set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"- Training samples: {len(X_train)}")
    print(f"- Testing samples:  {len(X_test)}")

    # Define models to train and compare
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    results = []
    trained_pipelines = {}
    predictions_map = {}

    print("\n" + "=" * 70)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 70)

    for name, regressor in models.items():
        # Fresh preprocessor inside each pipeline avoids data leakage
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numerical_features, categorical_features)),
                ("regressor", regressor),
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append(
            {
                "Model": name,
                "MAE": round(mae, 4),
                "MSE": round(mse, 4),
                "R2_Score": round(r2, 4),
            }
        )
        trained_pipelines[name] = pipeline
        predictions_map[name] = y_pred

        print(f"\n{name}:")
        print(f"  - MAE      : {mae:.4f}")
        print(f"  - MSE      : {mse:.4f}")
        print(f"  - R2 Score : {r2:.4f}")

    # Create comparison DataFrame sorted by highest R2 Score (and lowest MAE on ties)
    results_df = pd.DataFrame(results).sort_values(
        by=["R2_Score", "MAE"], ascending=[False, True]
    ).reset_index(drop=True)

    print("\nModel Comparison Table:")
    print(results_df.to_string(index=False))

    # Select best model
    best_model_name = results_df.loc[0, "Model"]
    best_pipeline = trained_pipelines[best_model_name]
    best_metrics = results_df.loc[0].to_dict()
    best_preds = predictions_map[best_model_name]

    print(f"\nBest-Performing Model Selected: {best_model_name}")
    print(
        f"  MAE={best_metrics['MAE']:.4f} | MSE={best_metrics['MSE']:.4f} | R2={best_metrics['R2_Score']:.4f}"
    )

    # Save evaluation charts
    save_model_evaluation_plots(results_df, y_test, best_preds, best_model_name)

    # Collect feature stats & category options for the Streamlit app
    numeric_stats = {}
    for col in numerical_features:
        numeric_stats[col] = {
            "min": int(X[col].min()),
            "max": int(X[col].max()),
            "median": int(round(X[col].median())),
        }

    categorical_options = {}
    for col in categorical_features:
        categorical_options[col] = sorted(X[col].unique().tolist())

    # Save the best model pipeline and metadata using Joblib
    model_path = MODELS_DIR / "best_model.joblib"
    metadata_path = MODELS_DIR / "model_metadata.joblib"

    joblib.dump(best_pipeline, model_path)

    metadata = {
        "best_model_name": best_model_name,
        "best_metrics": best_metrics,
        "all_metrics": results_df.to_dict(orient="records"),
        "target_column": TARGET_COLUMN,
        "feature_columns": list(X.columns),
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "numeric_stats": numeric_stats,
        "categorical_options": categorical_options,
        "dataset_rows": int(len(df)),
        "dataset_columns": int(df.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    joblib.dump(metadata, metadata_path)

    # Also save metrics as a readable CSV file
    results_df.to_csv(MODELS_DIR / "model_metrics.csv", index=False)

    print("\n" + "=" * 70)
    print("MODEL SAVED SUCCESSFULLY")
    print("=" * 70)
    print(f"- Trained model pipeline : {model_path}")
    print(f"- Model metadata         : {metadata_path}")
    print(f"- Evaluation metrics CSV : {MODELS_DIR / 'model_metrics.csv'}")
    print(f"- Visualizations folder  : {OUTPUTS_DIR}")


def main() -> None:
    print("Starting Student Performance Prediction System pipeline...")
    raw_df = load_data(DATA_PATH)
    perform_eda(raw_df)
    cleaned_df = clean_data(raw_df)
    create_visualizations(cleaned_df)
    train_and_evaluate(cleaned_df)
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
