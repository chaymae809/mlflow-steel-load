"""
Dashboard Streamlit - MLflow Steel Load
Lancer depuis la racine du projet :
    streamlit run dashboard.py

Le dashboard lit data/processed/steel_clean.csv en priorité,
puis data/raw/Steel_industry_data.csv.
"""

from pathlib import Path
import os
import warnings

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# -------------------- Configuration --------------------
st.set_page_config(
    page_title="Steel Load | ML Dashboard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    ROOT / "data" / "processed" / "steel_clean.csv",
    ROOT / "data" / "raw" / "Steel_industry_data.csv",
]
DEFAULT_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

COLORS = {
    "background": "#0E1117",
    "card": "#1B2230",
    "text": "#F2F4F8",
    "muted": "#9AA4B2",
    "accent": "#4F8BF9",
}

# -------------------- Helpers --------------------
@st.cache_data(show_spinner=False)
def load_csv(path_string: str, modified_time: float) -> pd.DataFrame:
    """Cache CSV by path and modification time."""
    return pd.read_csv(path_string)


def find_dataset():
    for path in DATA_CANDIDATES:
        if path.exists():
            try:
                df = load_csv(str(path), path.stat().st_mtime)
                return df, path
            except Exception as exc:
                st.error(f"Impossible de lire {path.name}: {exc}")
    return None, None


def numeric_columns(df):
    return df.select_dtypes(include="number").columns.tolist()


def detect_target(df):
    preferred = ["Load_Type", "load_type", "target", "Target", "label", "Label", "y"]
    for col in preferred:
        if col in df.columns:
            return col
    # In the Steel Industry dataset, Load_Type is normally the target.
    return None


def metric_card(label, value, help_text=None):
    st.metric(label=label, value=value, help=help_text)


def get_mlflow_runs(tracking_uri, experiment_name=None):
    """Return MLflow runs; return an empty frame if MLflow is unavailable."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        experiments = client.search_experiments()
        if experiment_name and experiment_name != "Tous":
            experiments = [e for e in experiments if e.name == experiment_name]

        rows = []
        for exp in experiments:
            runs = client.search_runs(
                experiment_ids=[exp.experiment_id],
                order_by=["attributes.start_time DESC"],
                max_results=500,
            )
            for run in runs:
                row = {
                    "experiment": exp.name,
                    "run_name": run.data.tags.get("mlflow.runName", "(sans nom)"),
                    "run_id": run.info.run_id,
                    "status": run.info.status,
                    "start_time": pd.to_datetime(run.info.start_time, unit="ms")
                    if run.info.start_time else pd.NaT,
                }
                for key, value in run.data.params.items():
                    row[f"param_{key}"] = value
                for key, value in run.data.metrics.items():
                    row[f"metric_{key}"] = value
                rows.append(row)
        return pd.DataFrame(rows), None
    except Exception as exc:
        return pd.DataFrame(), str(exc)


# -------------------- Sidebar --------------------
st.sidebar.title("🏭 Steel Load")
st.sidebar.caption("Machine Learning Monitoring Dashboard")
st.sidebar.divider()

tracking_uri = st.sidebar.text_input(
    "MLflow Tracking URI",
    value=DEFAULT_TRACKING_URI,
    help="Exemple : sqlite:///mlflow.db ou l'URL de votre serveur MLflow.",
)

df, dataset_path = find_dataset()

if df is None:
    st.title("Steel Load Dashboard")
    st.warning("Dataset introuvable.")
    st.markdown(
        "Placez le fichier nettoyé dans `data/processed/steel_clean.csv` "
        "ou le fichier original dans `data/raw/Steel_industry_data.csv`."
    )
    uploaded = st.file_uploader("Ou chargez temporairement un fichier CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        dataset_path = Path(uploaded.name)
    else:
        st.stop()

target = detect_target(df)
all_numeric = numeric_columns(df)

st.sidebar.success(f"Dataset : {dataset_path.name}")
st.sidebar.caption(f"{len(df):,} lignes · {len(df.columns)} colonnes")

pages = [
    "Vue générale",
    "Exploration des données",
    "Analyse de la cible",
    "Expériences MLflow",
]
page = st.sidebar.radio("Navigation", pages)

# -------------------- Header --------------------
st.title("Steel Load — Dashboard")
st.caption("Suivi des données, analyse de la consommation et expériences Machine Learning.")
st.divider()

# -------------------- Page 1 --------------------
if page == "Vue générale":
    st.subheader("Vue générale du dataset")

    missing = int(df.isna().sum().sum())
    duplicated = int(df.duplicated().sum())
    memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Nombre de lignes", f"{len(df):,}")
    with c2:
        metric_card("Nombre de colonnes", f"{len(df.columns)}")
    with c3:
        metric_card("Valeurs manquantes", f"{missing:,}")
    with c4:
        metric_card("Doublons", f"{duplicated:,}")

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Aperçu des données")
        st.dataframe(df.head(12), use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Types des colonnes")
        types_df = (
            df.dtypes.astype(str)
            .rename("Type")
            .reset_index()
            .rename(columns={"index": "Colonne"})
        )
        st.dataframe(types_df, use_container_width=True, hide_index=True)

    st.markdown("#### Qualité des données")
    quality = pd.DataFrame({
        "Colonne": df.columns,
        "Valeurs manquantes": [int(df[c].isna().sum()) for c in df.columns],
        "% manquant": [round(df[c].isna().mean() * 100, 2) for c in df.columns],
        "Valeurs uniques": [int(df[c].nunique(dropna=True)) for c in df.columns],
    }).sort_values("% manquant", ascending=False)
    st.dataframe(quality, use_container_width=True, hide_index=True)

    if all_numeric:
        st.markdown("#### Distribution des variables numériques")
        selected_num = st.selectbox("Variable à visualiser", all_numeric)
        fig = px.histogram(
            df, x=selected_num, nbins=35, marginal="box",
            title=f"Distribution de {selected_num}",
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

# -------------------- Page 2 --------------------
elif page == "Exploration des données":
    st.subheader("Exploration des données")

    if not all_numeric:
        st.info("Aucune colonne numérique détectée dans ce dataset.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("Variable X", all_numeric, index=0)
        with col2:
            y_default = 1 if len(all_numeric) > 1 else 0
            y_col = st.selectbox("Variable Y", all_numeric, index=y_default)

        color_options = ["Aucune"] + [
            c for c in df.columns if df[c].nunique(dropna=True) <= 20
        ]
        color_col = st.selectbox("Couleur / groupe (optionnel)", color_options)

        plot_df = df.copy()
        if len(plot_df) > 10000:
            plot_df = plot_df.sample(10000, random_state=42)

        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            color=None if color_col == "Aucune" else color_col,
            title=f"{y_col} en fonction de {x_col}",
            opacity=0.65,
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Corrélations")
        corr = df[all_numeric].corr(numeric_only=True)
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matrice de corrélation",
        )
        fig_corr.update_layout(template="plotly_dark")
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("#### Statistiques descriptives")
        st.dataframe(df[all_numeric].describe().T, use_container_width=True)

# -------------------- Page 3 --------------------
elif page == "Analyse de la cible":
    st.subheader("Analyse de la variable cible")

    if target is None:
        st.warning(
            "La cible n'a pas été détectée automatiquement. "
            "Sélectionnez la colonne cible ci-dessous."
        )
        target = st.selectbox("Colonne cible", df.columns.tolist())
    else:
        st.info(f"Variable cible détectée : **{target}**")

    counts = (
        df[target].astype(str)
        .value_counts(dropna=False)
        .rename_axis("Classe")
        .reset_index(name="Nombre")
    )
    counts["Pourcentage"] = (counts["Nombre"] / counts["Nombre"].sum() * 100).round(2)

    left, right = st.columns([1, 1])
    with left:
        fig = px.bar(
            counts, x="Classe", y="Nombre", text="Nombre",
            title=f"Répartition des classes — {target}",
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.pie(
            counts, names="Classe", values="Nombre",
            hole=0.45, title="Part de chaque classe",
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(counts, use_container_width=True, hide_index=True)

    if all_numeric:
        st.markdown("#### Variables numériques par classe")
        feature = st.selectbox("Choisir une variable numérique", all_numeric)
        fig = px.box(
            df, x=target, y=feature, color=target,
            title=f"{feature} selon {target}",
            points="outliers",
        )
        fig.update_layout(template="plotly_dark", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# -------------------- Page 4 --------------------
elif page == "Expériences MLflow":
    st.subheader("Suivi des expériences MLflow")
    st.caption(f"Tracking URI : `{tracking_uri}`")

    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        experiments = client.search_experiments()
        exp_names = ["Tous"] + sorted([e.name for e in experiments])
    except Exception as exc:
        exp_names = ["Tous"]
        st.error(
            "Connexion à MLflow impossible. Vérifiez que le serveur MLflow "
            "est lancé et que le Tracking URI est correct."
        )
        st.code(str(exc))

    selected_exp = st.selectbox("Expérience", exp_names)
    runs_df, error = get_mlflow_runs(tracking_uri, selected_exp)

    if error:
        st.warning(f"Impossible de récupérer les runs : {error}")
    elif runs_df.empty:
        st.info("Aucun run trouvé pour cette expérience.")
    else:
        st.success(f"{len(runs_df)} run(s) récupéré(s).")

        metric_cols = [
            c for c in runs_df.columns
            if c.startswith("metric_") and pd.api.types.is_numeric_dtype(runs_df[c])
        ]
        if metric_cols:
            metric_choice = st.selectbox(
                "Métrique à comparer",
                metric_cols,
                index=0,
                format_func=lambda x: x.replace("metric_", ""),
            )
            chart_df = runs_df.dropna(subset=[metric_choice]).copy()
            if not chart_df.empty:
                chart_df["Run"] = (
                    chart_df["run_name"].astype(str)
                    + " · "
                    + chart_df["run_id"].astype(str).str[:7]
                )
                fig = px.bar(
                    chart_df,
                    x="Run",
                    y=metric_choice,
                    color="experiment",
                    title=f"Comparaison des runs — {metric_choice.replace('metric_', '')}",
                    hover_data=["run_id", "status"],
                )
                fig.update_layout(template="plotly_dark", xaxis_tickangle=-25)
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Tableau des runs")
        preferred = [
            "experiment", "run_name", "status", "start_time", "run_id"
        ]
        visible = preferred + metric_cols
        st.dataframe(
            runs_df[[c for c in visible if c in runs_df.columns]],
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Voir aussi les paramètres enregistrés"):
            param_cols = [c for c in runs_df.columns if c.startswith("param_")]
            st.dataframe(
                runs_df[preferred + param_cols],
                use_container_width=True,
                hide_index=True,
            )

# -------------------- Footer --------------------
st.divider()
st.caption(
    "Steel Load · Dashboard de visualisation des données et de suivi MLflow. "
    "Les graphiques décrivent le dataset chargé et les runs réellement enregistrés."
)
