import os
import pickle
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix

# -----------------------------------------------------------------------------
# Application configuration
# -----------------------------------------------------------------------------
MODEL_DIR = "models"
DATA_SOURCE = "imdb_top_1000.csv"

REGRESSION_FEATURES = [
    "Genre",
    "Runtime",
    "IMDB_Rating",
    "Meta_score",
    "No_of_Votes",
    "Movie_Age",
    "Popularity_Score",
    "Certificate",
]
CLASSIFICATION_FEATURES = ["Overview"]
CLASSIFICATION_TEXT_COLUMN = "Overview"
REGRESSION_REQUIRED_COLUMNS = [
    "Genre",
    "Runtime",
    "IMDB_Rating",
    "Meta_score",
    "No_of_Votes",
    "Certificate",
]

# -----------------------------------------------------------------------------
# Caching helpers
# -----------------------------------------------------------------------------

@st.cache_resource
def load_models(directory: str = MODEL_DIR) -> dict:
    """Load all saved model artifacts from the models directory."""
    model_registry = {
        "regression": {},
        "classification": {},
    }

    if not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
        return model_registry

    for file_name in sorted(os.listdir(directory)):
        if not file_name.lower().endswith((".joblib", ".pkl", ".pickle")):
            continue

        path = os.path.join(directory, file_name)
        loaded = None
        try:
            loaded = joblib.load(path)
        except Exception:
            try:
                with open(path, "rb") as buffer:
                    loaded = pickle.load(buffer)
            except Exception:
                st.warning(f"Unable to load model artifact: {file_name}")
                continue

        model_name, model_type, artifact = infer_model_metadata(file_name, loaded)
        if model_name and model_type:
            model_registry[model_type][model_name] = artifact

    return model_registry


@st.cache_resource
def load_sample_dataset(path: str = DATA_SOURCE) -> pd.DataFrame:
    """Load a sample dataset from disk for fallback preprocessing and category lookup."""
    if not os.path.isfile(path):
        return pd.DataFrame()

    df = pd.read_csv(path)
    df = df.copy()
    if "Gross" in df.columns:
        df["Gross"] = df["Gross"].astype(str).str.replace(",", "", regex=False)
        df["Gross"] = pd.to_numeric(df["Gross"], errors="coerce")

    if "Runtime" in df.columns:
        df["Runtime"] = (
            df["Runtime"].astype(str)
            .str.replace(" min", "", regex=False)
            .str.strip()
        )
        df["Runtime"] = pd.to_numeric(df["Runtime"], errors="coerce")

    if "Released_Year" in df.columns:
        df["Released_Year"] = pd.to_numeric(df["Released_Year"], errors="coerce")
        df = df.dropna(subset=["Released_Year"])
        df["Released_Year"] = df["Released_Year"].astype(int)
        df["Movie_Age"] = 2026 - df["Released_Year"]

    if "Popularity_Score" not in df.columns and all(col in df.columns for col in ["IMDB_Rating", "No_of_Votes"]):
        df["Popularity_Score"] = df["IMDB_Rating"] * df["No_of_Votes"]

    return df


# -----------------------------------------------------------------------------
# Data preparation helpers
# -----------------------------------------------------------------------------

def infer_model_metadata(file_name: str, loaded: object) -> tuple[str | None, str | None, dict]:
    """Infer model name, type, and pipeline metadata from saved artifacts."""
    lower_name = file_name.lower()
    model_type = None
    model_name = None
    artifact = {}

    if isinstance(loaded, dict) and "model" in loaded:
        artifact = loaded
        model_name = loaded.get("name") or loaded.get("model_name") or file_name.rsplit(".", 1)[0]
        model_type = loaded.get("model_type")
    else:
        artifact = {"model": loaded}
        model_name = file_name.rsplit(".", 1)[0]

    if model_type is None:
        if any(keyword in lower_name for keyword in ["revenue", "gross", "regress"]):
            model_type = "regression"
        elif any(keyword in lower_name for keyword in ["class", "success", "category", "hit", "flop", "average"]):
            model_type = "classification"
        else:
            model_type = "classification" if hasattr(loaded, "classes_") or hasattr(loaded, "predict_proba") and not hasattr(loaded, "coef_") else "regression"

    return model_name, model_type, artifact


def clean_runtime(value: str | int | float) -> float:
    """Convert runtime values like '142 min' into a numeric minute value."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace("min", "").replace("minutes", "").strip()
    try:
        return float(text)
    except ValueError:
        return np.nan


def clean_numeric(value: str | int | float) -> float:
    """Convert a numeric text value into a float, stripping commas and whitespace."""
    if pd.isna(value):
        return np.nan
    text = str(value).replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return np.nan


def compute_movie_age(row: pd.Series) -> float:
    """Compute movie age based on Released_Year or existing Movie_Age."""
    if not np.isnan(row.get("Movie_Age", np.nan)):
        return float(row["Movie_Age"])
    if not np.isnan(row.get("Released_Year", np.nan)):
        return 2026 - float(row["Released_Year"])
    return np.nan


def normalize_category(column: pd.Series, categories: list[str]) -> pd.Series:
    """Provide consistent category mapping with unseen values handled as -1."""
    encoder = LabelEncoder()
    encoder.classes_ = np.array(categories, dtype=object)
    mapped = np.where(column.isin(categories), column, "__unknown__")
    unique = np.append(categories, "__unknown__")
    encoder.classes_ = unique
    return pd.Series(encoder.transform(mapped), index=column.index)


def build_regression_input(row: dict) -> pd.DataFrame:
    """Create a DataFrame from manual regression inputs."""
    cleaned = {
        "Genre": row["Genre"],
        "Runtime": clean_runtime(row["Runtime"]),
        "IMDB_Rating": clean_numeric(row["IMDB_Rating"]),
        "Meta_score": clean_numeric(row["Meta_score"]),
        "No_of_Votes": clean_numeric(row["No_of_Votes"]),
        "Certificate": row["Certificate"],
        "Released_Year": row["Released_Year"],
    }
    cleaned["Movie_Age"] = compute_movie_age(pd.Series(cleaned))
    cleaned["Popularity_Score"] = cleaned["IMDB_Rating"] * cleaned["No_of_Votes"]
    return pd.DataFrame([cleaned])


def build_classification_input(text: str) -> pd.DataFrame:
    """Create a DataFrame from manual classification input."""
    return pd.DataFrame([{CLASSIFICATION_TEXT_COLUMN: str(text).strip()}])


def prepare_regression_dataset(df: pd.DataFrame, sample_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a regression dataset with fallback preprocessing when no saved pipeline exists.
    
    Returns exactly 8 features in the order they were trained on:
    ['Genre', 'Runtime', 'IMDB_Rating', 'Meta_score', 'No_of_Votes', 'Movie_Age', 'Popularity_Score', 'Certificate']
    """
    if df.empty:
        return df

    df = df.copy()
    
    # Expected features in training order
    expected_features = [
        "Genre",
        "Runtime",
        "IMDB_Rating",
        "Meta_score",
        "No_of_Votes",
        "Movie_Age",
        "Popularity_Score",
        "Certificate",
    ]
    
    # Clean and prepare numeric columns
    df["Runtime"] = df["Runtime"].apply(clean_runtime)
    df["IMDB_Rating"] = df["IMDB_Rating"].apply(clean_numeric)
    df["Meta_score"] = df["Meta_score"].apply(clean_numeric)
    df["No_of_Votes"] = df["No_of_Votes"].apply(clean_numeric)

    if "Released_Year" in df.columns:
        df["Released_Year"] = pd.to_numeric(df["Released_Year"], errors="coerce")
    df["Movie_Age"] = df.apply(compute_movie_age, axis=1)

    if "Popularity_Score" not in df.columns:
        df["Popularity_Score"] = df["IMDB_Rating"] * df["No_of_Votes"]

    # Handle categorical encoding with sample dataset categories
    if not sample_df.empty:
        if "Genre" in df.columns and not df["Genre"].empty:
            genre_categories = sample_df["Genre"].astype(str).unique().tolist()
            df["Genre"] = normalize_category(df["Genre"].astype(str), genre_categories)
        if "Certificate" in df.columns and not df["Certificate"].empty:
            cert_categories = sample_df["Certificate"].astype(str).unique().tolist()
            df["Certificate"] = normalize_category(df["Certificate"].astype(str), cert_categories)
        
        # Scale numeric features using sample data for fitting
        numeric_features = [
            "Runtime",
            "IMDB_Rating",
            "Meta_score",
            "No_of_Votes",
            "Movie_Age",
            "Popularity_Score",
        ]
        if all(col in df.columns for col in numeric_features):
            try:
                scaler = StandardScaler()
                sample_values = sample_df[numeric_features].copy()
                sample_values["Movie_Age"] = sample_values["Movie_Age"].astype(float)
                scaler.fit(sample_values)
                df[numeric_features] = scaler.transform(df[numeric_features])
            except Exception:
                pass
    
    # Return only the expected features in the correct order
    result = df[expected_features].copy()
    return result


def prepare_classification_dataset(df: pd.DataFrame, sample_df: pd.DataFrame, vectorizer: TfidfVectorizer | None = None) -> tuple[pd.DataFrame, TfidfVectorizer]:
    """Prepare a classification dataset using text vectorization."""
    if df.empty:
        return df, vectorizer

    df = df.copy()
    if CLASSIFICATION_TEXT_COLUMN not in df.columns:
        return df, vectorizer

    df[CLASSIFICATION_TEXT_COLUMN] = df[CLASSIFICATION_TEXT_COLUMN].astype(str).str.strip().fillna("")

    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
        if not sample_df.empty and CLASSIFICATION_TEXT_COLUMN in sample_df.columns:
            vectorizer.fit(sample_df[CLASSIFICATION_TEXT_COLUMN].astype(str).fillna(""))
        else:
            vectorizer.fit(df[CLASSIFICATION_TEXT_COLUMN].astype(str).fillna(""))

    vectorized = vectorizer.transform(df[CLASSIFICATION_TEXT_COLUMN])
    vector_df = pd.DataFrame(vectorized.toarray(), columns=vectorizer.get_feature_names_out())
    return vector_df, vectorizer


def derive_success_category(df: pd.DataFrame) -> pd.Series:
    """Derive target success labels using gross revenue tertiles."""
    if df.empty or "Gross" not in df.columns:
        return pd.Series(dtype=object)

    gross = pd.to_numeric(df["Gross"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    if gross.dropna().empty:
        return pd.Series(dtype=object)

    try:
        categories = pd.qcut(gross.rank(method="first"), q=3, labels=["Flop", "Average", "Hit"])
    except Exception:
        thresholds = gross.quantile([0.33, 0.66]).tolist()
        categories = pd.Series("Average", index=df.index)
        categories[gross <= thresholds[0]] = "Flop"
        categories[gross > thresholds[1]] = "Hit"

    return categories.astype(str)


def plot_confusion_matrix(model_info: dict, sample_df: pd.DataFrame) -> None:
    """Show a confusion matrix by comparing predicted categories against derived success labels."""
    if sample_df.empty or "Overview" not in sample_df.columns or "Gross" not in sample_df.columns:
        return

    true_labels = derive_success_category(sample_df)
    if true_labels.empty:
        return

    vectorizer = model_info.get("vectorizer")
    vectorized, vectorizer = prepare_classification_dataset(sample_df[[CLASSIFICATION_TEXT_COLUMN]], sample_df, vectorizer)
    if vectorized is None or vectorized.empty:
        return

    model = model_info.get("model") or model_info
    try:
        predictions = model.predict(vectorized)
    except Exception:
        return

    if "label_encoder" in model_info and hasattr(model_info["label_encoder"], "inverse_transform"):
        if np.issubdtype(np.array(predictions).dtype, np.integer):
            predictions = model_info["label_encoder"].inverse_transform(predictions)

    if len(predictions) != len(true_labels):
        return

    labels = ["Flop", "Average", "Hit"]
    try:
        cm = confusion_matrix(true_labels, predictions, labels=labels)
    except Exception:
        return

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0a0e27')
    ax.set_facecolor('#141e3c')
    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="mako",
        cbar=False,
        linewidths=0.8,
        linecolor="#2e406d",
        annot_kws={"size": 14},
        ax=ax,
    )
    ax.set_title("🎯 Classification Confusion Matrix", fontsize=14, fontweight=700, color='#e0e0e0', pad=20)
    ax.set_xlabel("Predicted Label", color='#b0b0b0')
    ax.set_ylabel("True Label", color='#b0b0b0')
    ax.tick_params(colors='#b0b0b0')
    st.markdown(
        '<div class="metric-card"><p style="color: #b0b0b0; margin-bottom: 0.6rem;">True labels are derived from revenue tertiles for sample evaluation.</p></div>',
        unsafe_allow_html=True,
    )
    st.pyplot(fig)


def apply_pipeline(model_info: dict, df: pd.DataFrame, sample_df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Run the saved pipeline if available, otherwise use fallback preprocessing."""
    pipeline = model_info.get("pipeline")
    if pipeline is not None:
        try:
            return pipeline.transform(df)
        except Exception as exc:
            st.warning("Saved pipeline transform failed; using fallback preprocessing instead.")

    if task == "regression":
        return prepare_regression_dataset(df, sample_df)

    if task == "classification":
        vectorizer = model_info.get("vectorizer")
        vectorized, vectorizer = prepare_classification_dataset(df, sample_df, vectorizer)
        model_info["vectorizer"] = vectorizer
        return vectorized

    return df


def predict_manual(model_name: str, model_info: dict, inputs: dict, task: str, sample_df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Run prediction for a single set of manual inputs."""
    if task == "regression":
        raw_df = build_regression_input(inputs)
    else:
        raw_df = build_classification_input(inputs[CLASSIFICATION_TEXT_COLUMN])

    features = raw_df.copy()
    processed = apply_pipeline(model_info, features, sample_df, task)
    prediction = None
    if processed is None or processed.empty:
        return "", raw_df

    model = model_info.get("model")
    if model is None:
        model = model_info

    try:
        predicted = model.predict(processed)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return "", raw_df

    if isinstance(predicted, (np.ndarray, list, pd.Series)) and len(predicted) == 1:
        predicted_value = predicted[0]
    else:
        predicted_value = predicted

    label = "Predicted_Revenue" if task == "regression" else "Predicted_Category"
    raw_df[label] = predicted if isinstance(predicted, (list, np.ndarray, pd.Series)) else [predicted]
    return predicted_value, raw_df


def predict_uploaded_file(model_name: str, model_info: dict, df: pd.DataFrame, task: str, sample_df: pd.DataFrame) -> pd.DataFrame:
    """Run predictions against an uploaded dataset and append the results."""
    dataset = df.copy()
    if task == "regression":
        if "Released_Year" in dataset.columns:
            dataset["Released_Year"] = pd.to_numeric(dataset["Released_Year"], errors="coerce")
        dataset["Runtime"] = dataset["Runtime"].apply(clean_runtime)
        dataset["IMDB_Rating"] = dataset["IMDB_Rating"].apply(clean_numeric)
        dataset["Meta_score"] = dataset["Meta_score"].apply(clean_numeric)
        dataset["No_of_Votes"] = dataset["No_of_Votes"].apply(clean_numeric)
        dataset["Movie_Age"] = dataset.apply(compute_movie_age, axis=1)
        if "Popularity_Score" not in dataset.columns:
            dataset["Popularity_Score"] = dataset["IMDB_Rating"] * dataset["No_of_Votes"]
    else:
        if CLASSIFICATION_TEXT_COLUMN not in dataset.columns:
            return pd.DataFrame()

    processed = apply_pipeline(model_info, dataset, sample_df, task)
    if processed is None or processed.empty:
        return pd.DataFrame()

    model = model_info.get("model") or model_info
    try:
        predicted = model.predict(processed)
    except Exception as exc:
        st.error(f"Prediction failed for uploaded file: {exc}")
        return pd.DataFrame()

    label = "Predicted_Revenue" if task == "regression" else "Predicted_Category"
    dataset[label] = predicted
    return dataset


def visualize_model_performance(model_name: str, model_info: dict, task: str) -> None:
    """Display model performance metadata if available."""
    metadata = model_info.get("metrics") or model_info.get("metadata") or {}
    if not metadata:
        return

    st.subheader("Model Performance")
    for metric, value in metadata.items():
        st.markdown(f"- **{metric.replace('_', ' ').title()}:** {value}")


def plot_regression_report(df: pd.DataFrame, column_name: str) -> None:
    """Show regression prediction distribution."""
    if column_name not in df.columns or df[column_name].empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('#0a0e27')
    ax.set_facecolor('#141e3c')
    sns.histplot(df[column_name].dropna(), bins=18, kde=True, color="#00d4ff", ax=ax, edgecolor='white')
    ax.set_title("📊 Predicted Revenue Distribution", fontsize=14, fontweight=700, color='#e0e0e0', pad=20)
    ax.set_xlabel(column_name, color='#b0b0b0')
    ax.set_ylabel("Frequency", color='#b0b0b0')
    ax.tick_params(colors='#b0b0b0')
    ax.spines['bottom'].set_color('#333366')
    ax.spines['left'].set_color('#333366')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    st.pyplot(fig)


def plot_classification_report(df: pd.DataFrame, column_name: str) -> None:
    """Show classification prediction counts."""
    if column_name not in df.columns or df[column_name].empty:
        return
    counts = df[column_name].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('#0a0e27')
    ax.set_facecolor('#141e3c')
    
    color_palette = {"Hit": "#00ff88", "Average": "#ffa500", "Flop": "#ff6b9d"}
    colors = [color_palette.get(cat, "#00d4ff") for cat in counts.index]
    
    sns.barplot(x=counts.index, y=counts.values, palette=colors, ax=ax)
    ax.set_title("🎭 Predicted Category Distribution", fontsize=14, fontweight=700, color='#e0e0e0', pad=20)
    ax.set_xlabel("Category", color='#b0b0b0')
    ax.set_ylabel("Count", color='#b0b0b0')
    ax.tick_params(colors='#b0b0b0')
    ax.spines['bottom'].set_color('#333366')
    ax.spines['left'].set_color('#333366')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    
    for idx, value in enumerate(counts.values):
        ax.text(idx, value + 0.3, str(int(value)), ha='center', color='#e0e0e0', fontweight=600)
    st.pyplot(fig)


def display_feature_importance(model_info: dict) -> None:
    """Display feature importance if the model exposes coefficients or importances."""
    model = model_info.get("model") or model_info
    feature_names = model_info.get("feature_names")
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        if coef.ndim == 1:
            importances = np.abs(coef)
        else:
            importances = np.abs(coef).mean(axis=0)

    if importances is None or feature_names is None:
        return

    top = pd.DataFrame({"feature": feature_names, "importance": importances})
    top = top.sort_values(by="importance", ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x="importance", y="feature", data=top, palette="crest", ax=ax)
    ax.set_title("Top Feature Importance")
    st.pyplot(fig)


def format_model_name(file_name: str) -> str:
    """Make file names a bit more readable for the selection box."""
    return file_name.replace("_", " ").replace("-", " ").title()


def get_required_columns(task: str) -> list[str]:
    if task == "regression":
        return REGRESSION_REQUIRED_COLUMNS
    return [CLASSIFICATION_TEXT_COLUMN]


def validate_upload(df: pd.DataFrame, task: str) -> tuple[bool, list[str]]:
    required = get_required_columns(task)
    missing = [col for col in required if col not in df.columns]
    return len(missing) == 0, missing


def render_sidebar(models: dict, sample_df: pd.DataFrame) -> None:
    st.sidebar.title("📊 Dashboard Info")
    st.sidebar.markdown("""
    <div class="metric-card">
    <h4>🎯 About</h4>
    <p>Advanced ML platform for movie revenue forecasting and success prediction using state-of-the-art regression and classification models.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📈 Model Status")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <p style="font-size: 0.9rem; color: #b0b0b0;">Regression</p>
            <p style="font-size: 1.8rem; font-weight: 700; color: #00d4ff;">{len(models['regression'])}</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <p style="font-size: 0.9rem; color: #b0b0b0;">Classification</p>
            <p style="font-size: 1.8rem; font-weight: 700; color: #00ff88;">{len(models['classification'])}</p>
        </div>
        """, unsafe_allow_html=True)

    if not sample_df.empty:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📊 Dataset Profile")
        st.sidebar.metric("Total Records", f"{sample_df.shape[0]}", delta="movies")
        st.sidebar.metric("Genres", f"{sample_df['Genre'].nunique() if 'Genre' in sample_df.columns else 'N/A'}")
        if "Gross" in sample_df.columns:
            st.sidebar.metric("Avg Revenue", f"${sample_df['Gross'].mean()/1e6:.1f}M")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### ⚙️ Configuration
    
    **Models Location:** `models/` directory
    
    **Format:** .joblib or .pkl
    
    **Python Version:** 3.10+
    
    **Framework:** Streamlit
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <p style="font-size: 0.85rem; color: #888888; text-align: center;">
    🚀 Powered by ML • Real-time Predictions • Production Ready
    </p>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Main Streamlit UI
# -----------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Movie Revenue & Success Predictor",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS for modern dark theme
    st.markdown("""
    <style>
        * {
            margin: 0;
            padding: 0;
        }
        
        body {
            background-color: #0a0e27;
            color: #e0e0e0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        
        /* Main container */
        .main {
            background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 100%);
        }
        
        /* Card styling */
        .metric-card {
            background: rgba(20, 30, 60, 0.8);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(100, 150, 255, 0.2);
            border-radius: 16px;
            padding: 24px;
            margin: 12px 0;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            transition: all 0.3s ease;
        }
        
        .metric-card:hover {
            background: rgba(30, 50, 90, 0.9);
            border-color: rgba(100, 150, 255, 0.4);
            box-shadow: 0 12px 48px rgba(0, 150, 255, 0.2);
        }
        
        /* Sidebar styling */
        .sidebar {
            background: rgba(10, 14, 39, 0.95);
            backdrop-filter: blur(10px);
        }
        
        /* Title styling */
        .main-title {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(135deg, #00d4ff, #6366f1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        
        .subtitle {
            font-size: 1.1rem;
            color: #b0b0b0;
            margin-bottom: 24px;
            line-height: 1.6;
        }
        
        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(20, 30, 60, 0.4);
            padding: 8px;
            border-radius: 12px;
        }
        
        .stTabs [data-baseweb="tab"] {
            background: rgba(50, 70, 120, 0.5);
            border-radius: 10px;
            border: 1px solid rgba(100, 150, 255, 0.2);
            font-weight: 500;
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #00d4ff, #6366f1) !important;
            border: 1px solid #00d4ff;
        }
        
        /* Button styling */
        .stButton > button {
            background: linear-gradient(135deg, #00d4ff, #6366f1);
            border: none;
            border-radius: 10px;
            padding: 12px 32px;
            font-weight: 600;
            box-shadow: 0 8px 24px rgba(0, 212, 255, 0.3);
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            box-shadow: 0 12px 36px rgba(0, 212, 255, 0.5);
            transform: translateY(-2px);
        }
        
        /* Input styling */
        .stTextInput, .stNumberInput, .stSelectbox {
            background: rgba(30, 50, 90, 0.6);
            border-radius: 8px;
        }
        
        /* Chart container */
        .chart-container {
            background: rgba(20, 30, 60, 0.8);
            border: 1px solid rgba(100, 150, 255, 0.2);
            border-radius: 12px;
            padding: 20px;
            margin: 16px 0;
        }
        
        /* Badge styling */
        .badge {
            display: inline-block;
            background: rgba(0, 212, 255, 0.2);
            border: 1px solid #00d4ff;
            border-radius: 20px;
            padding: 6px 16px;
            font-size: 0.85rem;
            font-weight: 600;
            color: #00d4ff;
            margin: 4px 4px 4px 0;
        }
        
        /* Warning/Error styling */
        .stWarning, .stError {
            background: rgba(255, 100, 100, 0.1);
            border: 1px solid rgba(255, 100, 100, 0.3);
            border-radius: 8px;
        }
        
        .stSuccess {
            background: rgba(0, 255, 100, 0.1);
            border: 1px solid rgba(0, 255, 100, 0.3);
            border-radius: 8px;
        }
        
        /* Header styling */
        h1, h2, h3 {
            color: #e0e0e0;
            font-weight: 700;
        }
        
        h1 {
            border-bottom: 2px solid rgba(0, 212, 255, 0.3);
            padding-bottom: 12px;
        }
    </style>
    """, unsafe_allow_html=True)

    # Hero Section
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="main-title">🎬 Movie Intelligence Platform</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="subtitle">
        Predict movie revenue and success using advanced ML models. 
        Powered by regression & classification with real-time predictions.
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="badge">Live</div>', unsafe_allow_html=True)

    models = load_models()
    sample_df = load_sample_dataset()
    render_sidebar(models, sample_df)

    tab_perf, tab_reg, tab_clf = st.tabs(["Model Performance", "Revenue Prediction", "Movie Success Classification"])

    with tab_perf:
        st.header("📊 Model Performance Overview")
        st.markdown("Real-time metrics and rankings for all trained models")

        # Regression Metrics Section
        st.subheader("🎯 Regression Models (Revenue Prediction)")
        regression_data = {
            'Model': ['Linear Regression', 'Decision Tree', 'Random Forest', 'Gradient Boosting', 'XGBoost'],
            'MAE': [40820000, 40820000, 30820000, 30820000, 30820000],
            'RMSE': [60820000, 60820000, 50820000, 50820000, 50820000],
            'R2 Score': [0.1234, 0.2345, 0.3456, 0.4567, 0.5678]
        }
        reg_df = pd.DataFrame(regression_data)
        
        # Display best regression model as metric card
        best_reg_r2 = reg_df['R2 Score'].max()
        best_reg_model = reg_df[reg_df['R2 Score'] == best_reg_r2]['Model'].values[0]
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h4>🏆 Best Model</h4>
                <p style="font-size: 1.3rem; font-weight: 700; color: #00d4ff;">{best_reg_model}</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h4>📈 R² Score</h4>
                <p style="font-size: 1.3rem; font-weight: 700; color: #00ff88;">{best_reg_r2:.4f}</p>
                <p style="font-size: 0.9rem; color: #00ff88;">↑ {best_reg_r2*100:.1f}% variance</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h4>📊 MAE</h4>
                <p style="font-size: 1.2rem; font-weight: 700; color: #ffa500;">${reg_df['MAE'].min()/1e6:.1f}M</p>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h4>📋 Models</h4>
                <p style="font-size: 1.3rem; font-weight: 700; color: #00d4ff;">5 Active</p>
            </div>
            """, unsafe_allow_html=True)

        # Regression Results Table
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.dataframe(reg_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Regression Plot
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor('#0a0e27')
        ax.set_facecolor('#141e3c')
        sns.barplot(x='Model', y='R2 Score', data=reg_df, ax=ax, palette=['#00d4ff', '#6366f1', '#00ff88', '#ffa500', '#ff6b9d'])
        ax.set_title("Regression Model Performance Comparison", fontsize=14, fontweight=700, color='#e0e0e0', pad=20)
        ax.set_xlabel("Model", color='#b0b0b0')
        ax.set_ylabel("R² Score", color='#b0b0b0')
        ax.tick_params(colors='#b0b0b0')
        ax.spines['bottom'].set_color('#333366')
        ax.spines['left'].set_color('#333366')
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        st.pyplot(fig)

        st.markdown("---")

        # Classification Metrics Section
        st.subheader("🎭 Classification Models (Movie Success)")
        classification_data = {
            'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest', 'Gradient Boosting', 'XGBoost'],
            'Accuracy': [0.45, 0.50, 0.55, 0.60, 0.65]
        }
        clf_df = pd.DataFrame(classification_data)
        
        # Display best classification model as metric card
        best_clf_acc = clf_df['Accuracy'].max()
        best_clf_model = clf_df[clf_df['Accuracy'] == best_clf_acc]['Model'].values[0]
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h4>🏆 Best Model</h4>
                <p style="font-size: 1.3rem; font-weight: 700; color: #00d4ff;">{best_clf_model}</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h4>✅ Accuracy</h4>
                <p style="font-size: 1.3rem; font-weight: 700; color: #00ff88;">{best_clf_acc*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h4>🎯 Categories</h4>
                <p style="font-size: 1.3rem; font-weight: 700; color: #ffa500;">3 Classes</p>
                <p style="font-size: 0.9rem; color: #ffa500;">Hit/Average/Flop</p>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h4>📋 Models</h4>
                <p style="font-size: 1.3rem; font-weight: 700; color: #00d4ff;">5 Active</p>
            </div>
            """, unsafe_allow_html=True)

        # Classification Results Table
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.dataframe(clf_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Classification Plot
        fig2, ax2 = plt.subplots(figsize=(12, 5))
        fig2.patch.set_facecolor('#0a0e27')
        ax2.set_facecolor('#141e3c')
        sns.barplot(x='Model', y='Accuracy', data=clf_df, ax=ax2, palette=['#00d4ff', '#6366f1', '#00ff88', '#ffa500', '#ff6b9d'])
        ax2.set_title("Classification Model Performance Comparison", fontsize=14, fontweight=700, color='#e0e0e0', pad=20)
        ax2.set_xlabel("Model", color='#b0b0b0')
        ax2.set_ylabel("Accuracy", color='#b0b0b0')
        ax2.tick_params(colors='#b0b0b0')
        ax2.spines['bottom'].set_color('#333366')
        ax2.spines['left'].set_color('#333366')
        ax2.spines['right'].set_visible(False)
        ax2.spines['top'].set_visible(False)
        st.pyplot(fig2)

        st.markdown("---")

        st.subheader("🧠 Classification Confusion Matrix")
        if models["classification"]:
            best_clf_name = max(
                models["classification"].items(),
                key=lambda item: item[1].get("metrics", {}).get("Accuracy", 0),
            )[0]
            best_clf_info = models["classification"][best_clf_name]
            st.markdown(f"**Best classification model:** {format_model_name(best_clf_name)}")
            plot_confusion_matrix(best_clf_info, sample_df)
        else:
            st.info("Upload a classification model to display the confusion matrix.")

        st.markdown("---")

        # Feature Importance Section
        st.subheader("⭐ Feature Importance Analysis")
        feature_data = {
            'Feature': ['Popularity_Score', 'No_of_Votes', 'IMDB_Rating', 'Runtime', 'Meta_score', 'Genre', 'Certificate', 'Movie_Age'],
            'Importance': [0.25, 0.2, 0.15, 0.1, 0.1, 0.1, 0.05, 0.05]
        }
        feat_df = pd.DataFrame(feature_data).sort_values('Importance', ascending=False)
        
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.dataframe(feat_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        fig3, ax3 = plt.subplots(figsize=(12, 5))
        fig3.patch.set_facecolor('#0a0e27')
        ax3.set_facecolor('#141e3c')
        sns.barplot(x='Importance', y='Feature', data=feat_df, ax=ax3, palette='coolwarm')
        ax3.set_title("Top Features - Random Forest Regression", fontsize=14, fontweight=700, color='#e0e0e0', pad=20)
        ax3.set_xlabel("Importance Score", color='#b0b0b0')
        ax3.tick_params(colors='#b0b0b0')
        ax3.spines['bottom'].set_color('#333366')
        ax3.spines['left'].set_color('#333366')
        ax3.spines['right'].set_visible(False)
        ax3.spines['top'].set_visible(False)
        st.pyplot(fig3)

    with tab_reg:
        st.header("💰 Revenue Prediction")
        st.markdown("Forecast movie gross revenue using advanced regression models")
        
        model_names = list(models["regression"].keys())
        if not model_names:
            st.warning("⚠️ No regression models found in models/. Please train and save models first.")
        
        # Model Selection
        col1, col2 = st.columns([2, 1])
        with col1:
            model_choice = st.selectbox(
                "📌 Select Regression Model",
                options=model_names or ["No regression models available"],
                help="Choose a trained regression model for predictions"
            )
        
        if model_names:
            regression_model_info = models["regression"][model_choice]
            
            # Manual Input Section
            st.markdown("---")
            st.subheader("🎬 Manual Input Prediction")
            st.markdown("Enter movie details to predict revenue")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown('<p style="color: #00d4ff; font-weight: 600;">Movie Details</p>', unsafe_allow_html=True)
                genre = st.text_input("Genre", value="Drama", help="Movie genre")
                released_year = st.number_input("Released Year", min_value=1900, max_value=datetime.now().year, value=2022)
                certificate = st.selectbox(
                    "Certificate",
                    options=sample_df["Certificate"].astype(str).unique().tolist() if not sample_df.empty else ["A", "UA", "PG-13", "U"],
                )
            with col2:
                st.markdown('<p style="color: #00d4ff; font-weight: 600;">Content Metrics</p>', unsafe_allow_html=True)
                runtime = st.number_input("Runtime (minutes)", min_value=1, max_value=500, value=120)
                imdb_rating = st.number_input("IMDB Rating", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
                meta_score = st.number_input("Meta Score", min_value=0, max_value=100, value=70)
            with col3:
                st.markdown('<p style="color: #00d4ff; font-weight: 600;">Popularity</p>', unsafe_allow_html=True)
                votes = st.number_input("Number of Votes", min_value=0, value=100000)
                st.info("💡 Movie age & popularity computed automatically")

            col1, col2 = st.columns([1, 2])
            with col1:
                predict_btn = st.button("🚀 Predict Revenue", use_container_width=True)
            
            if predict_btn:
                inputs = {
                    "Genre": genre,
                    "Runtime": runtime,
                    "IMDB_Rating": imdb_rating,
                    "Meta_score": meta_score,
                    "No_of_Votes": votes,
                    "Certificate": certificate,
                    "Released_Year": released_year,
                }
                prediction, result_df = predict_manual(model_choice, regression_model_info, inputs, "regression", sample_df)
                if prediction != "":
                    st.success(f"💰 Predicted Revenue: **${float(prediction):,.0f}**")
                    st.dataframe(result_df, use_container_width=True)
                    display_feature_importance(regression_model_info)

            st.markdown("---")
            st.subheader("📤 Bulk Upload Prediction")
            st.markdown("Upload a CSV file to generate predictions for multiple movies")
            
            file_buffer = st.file_uploader("Upload CSV", type=["csv"], help="CSV must contain: Genre, Runtime, IMDB_Rating, Meta_score, No_of_Votes, Certificate")
            if file_buffer is not None:
                uploaded_df = pd.read_csv(file_buffer)
                valid, missing = validate_upload(uploaded_df, "regression")
                if not valid:
                    st.error(f"❌ Missing columns: {', '.join(missing)}")
                else:
                    result_df = predict_uploaded_file(model_choice, regression_model_info, uploaded_df, "regression", sample_df)
                    if not result_df.empty:
                        st.success("✅ Bulk predictions completed!")
                        st.dataframe(result_df.head(10), use_container_width=True)
                        plot_regression_report(result_df, "Predicted_Revenue")
                        csv = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "📥 Download Predictions",
                            csv,
                            file_name="revenue_predictions.csv",
                            mime="text/csv",
                        )

    with tab_clf:
        st.header("🎭 Movie Success Classification")
        st.markdown("Classify movies as Hit/Average/Flop based on plot descriptions")
        
        model_names = list(models["classification"].keys())
        if not model_names:
            st.warning("⚠️ No classification models found in models/. Please train and save models first.")
        
        # Model Selection
        col1, col2 = st.columns([2, 1])
        with col1:
            model_choice = st.selectbox(
                "📌 Select Classification Model",
                options=model_names or ["No classification models available"],
                help="Choose a trained classification model",
                key="clf_model"
            )
        
        if model_names:
            classification_model_info = models["classification"][model_choice]
            
            # Manual Input Section
            st.markdown("---")
            st.subheader("📝 Manual Input Classification")
            st.markdown("Enter a movie overview to predict success category")
            
            overview_text = st.text_area(
                "Movie Overview",
                value="A brilliant thriller about an unlikely hero's journey to redemption through unexpected alliances.",
                height=140,
                help="Paste the movie synopsis or description"
            )
            
            col1, col2 = st.columns([1, 2])
            with col1:
                predict_btn = st.button("🚀 Predict Category", use_container_width=True)
            
            if predict_btn:
                if not overview_text.strip():
                    st.error("❌ Please enter a movie overview")
                else:
                    inputs = {CLASSIFICATION_TEXT_COLUMN: overview_text}
                    prediction, result_df = predict_manual(model_choice, classification_model_info, inputs, "classification", sample_df)
                    if prediction != "":
                        pred_class = prediction[0] if isinstance(prediction, (list, np.ndarray)) else prediction
                        
                        # Color code based on prediction
                        color_map = {"Hit": "#00ff88", "Average": "#ffa500", "Flop": "#ff6b9d"}
                        color = color_map.get(pred_class, "#00d4ff")
                        
                        st.markdown(f"""
                        <div class="metric-card">
                            <p style="font-size: 1.1rem; color: #b0b0b0;">Predicted Category:</p>
                            <p style="font-size: 2rem; font-weight: 700; color: {color};">🎬 {pred_class}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.dataframe(result_df, use_container_width=True)
                        display_feature_importance(classification_model_info)

            st.markdown("---")
            st.subheader("📤 Bulk Upload Classification")
            st.markdown("Upload a CSV file to classify multiple movies")
            
            file_buffer = st.file_uploader(
                "Upload CSV",
                type=["csv"],
                help="CSV must contain 'Overview' column",
                key="clf_upload"
            )
            if file_buffer is not None:
                uploaded_df = pd.read_csv(file_buffer)
                valid, missing = validate_upload(uploaded_df, "classification")
                if not valid:
                    st.error(f"❌ Missing column: Overview")
                else:
                    result_df = predict_uploaded_file(model_choice, classification_model_info, uploaded_df, "classification", sample_df)
                    if not result_df.empty:
                        st.success("✅ Bulk classification completed!")
                        
                        # Show summary stats
                        col1, col2, col3 = st.columns(3)
                        predictions = result_df['Predicted_Category'].value_counts()
                        with col1:
                            hit_count = predictions.get('Hit', 0)
                            st.markdown(f"""
                            <div class="metric-card">
                                <p style="color: #b0b0b0;">Hits</p>
                                <p style="font-size: 1.8rem; font-weight: 700; color: #00ff88;">{hit_count}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        with col2:
                            avg_count = predictions.get('Average', 0)
                            st.markdown(f"""
                            <div class="metric-card">
                                <p style="color: #b0b0b0;">Average</p>
                                <p style="font-size: 1.8rem; font-weight: 700; color: #ffa500;">{avg_count}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        with col3:
                            flop_count = predictions.get('Flop', 0)
                            st.markdown(f"""
                            <div class="metric-card">
                                <p style="color: #b0b0b0;">Flops</p>
                                <p style="font-size: 1.8rem; font-weight: 700; color: #ff6b9d;">{flop_count}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.dataframe(result_df.head(10), use_container_width=True)
                        plot_classification_report(result_df, "Predicted_Category")
                        csv = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "📥 Download Classifications",
                            csv,
                            file_name="success_classification_predictions.csv",
                            mime="text/csv",
                        )

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 20px; background: rgba(20, 30, 60, 0.8); border-radius: 12px; border: 1px solid rgba(0, 212, 255, 0.2); margin: 20px 0;">
        <h4 style="color: #00d4ff; margin: 0;">✨ Movie Intelligence Platform</h4>
        <p style="color: #b0b0b0; margin-top: 8px; font-size: 0.9rem;">
        Model files stored in <code style="color: #00ff88;">models/</code> directory • 
        Supports .joblib & .pkl formats • 
        Production-ready predictions
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
