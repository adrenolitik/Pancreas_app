"""Interactive program for the pancreas.

Built on top of the mAIstro multi-agent framework (radiomics extraction,
exploratory data analysis) and the Radiomics Atlas (RADAPT) pancreas data.

Run:
    python pancreas_app.py
Then open the printed URL in a browser.

Environment variables:
    PANCREAS_DATA_DIR   directory with the atlas data files (default: program dir)
    PANCREAS_LANG       UI language: "ru" (default) or "en"
    PANCREAS_PORT/PORT  server port (default: 7860)
"""

import os
import tempfile
import shutil

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import gradio as gr
import SimpleITK as sitk
from radiomics import featureextractor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    mean_absolute_error, r2_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("PANCREAS_DATA_DIR", BASE_DIR)
LANG = os.environ.get("PANCREAS_LANG", "ru").lower()
PORT = int(os.environ.get("PANCREAS_PORT") or os.environ.get("PORT", "7860"))

# ---------- i18n ----------

T = {
    "ru": {
        "title": "Программа для поджелудочной железы",
        "subtitle": "На основе фреймворка **mAIstro** (радиомика, EDA) и атласа **Radiomics Atlas (RADAPT)**.\nДанные: здоровые контроли, 514 (NC) / 389 (PVP) пациентов.",
        "tab_eda": "1. Атлас: EDA",
        "tab_extract": "2. Извлечение признаков",
        "tab_compare": "3. Сравнение NC vs PVP",
        "tab_ml": "4. Модель (ML)",
        "mode": "Режим съёмки",
        "btn_summary": "Показать сводку",
        "summary": "Сводка",
        "feature": "Признак",
        "btn_hist": "Гистограмма",
        "btn_pca": "PCA",
        "btn_clust": "Кластеризация",
        "k": "k для KMeans",
        "plot": "График",
        "pca_txt": "PCA",
        "extract_md": "Загрузите КТ-изображение и маску поджелудочной (NIfTI).",
        "img": "КТ-изображение (.nii / .nii.gz)",
        "mask": "Маска поджелудочной (.nii / .nii.gz)",
        "btn_extract": "Извлечь признаки",
        "features": "Извлечённые признаки",
        "download": "Скачать CSV",
        "status": "Статус",
        "upload_both": "Загрузите оба файла (изображение и маску).",
        "extracted": "Извлечено признаков: {n} для {m} меток.",
        "err": "Ошибка: {e}",
        "compare": "Сравнить распределения",
        "ml_task": "Задача",
        "cls": "Классификация (пол)",
        "reg": "Регрессия (возраст)",
        "btn_train": "Обучить модель",
        "metrics": "Метрики",
        "importance": "Важность признаков",
        "no_patient_data": "Файл данных пациентов не найден.",
        "missing_data": "Не найдены файлы данных атласа поджелудочной:\n{paths}\n\nУкажите каталог через PANCREAS_DATA_DIR или см. README.",
        "file_not_found": "Файл данных не найден: {path}\nУкажите каталог через PANCREAS_DATA_DIR или см. README.",
        "not_enough_features": "Недостаточно признаков",
        "no_data": "Нет данных",
    },
    "en": {
        "title": "Pancreas program",
        "subtitle": "Built on **mAIstro** (radiomics, EDA) and **Radiomics Atlas (RADAPT)** pancreas data.\nHealthy controls: 514 (NC) / 389 (PVP) patients.",
        "tab_eda": "1. Atlas: EDA",
        "tab_extract": "2. Feature extraction",
        "tab_compare": "3. Compare NC vs PVP",
        "tab_ml": "4. Model (ML)",
        "mode": "Scan mode",
        "btn_summary": "Show summary",
        "summary": "Summary",
        "feature": "Feature",
        "btn_hist": "Histogram",
        "btn_pca": "PCA",
        "btn_clust": "Clustering",
        "k": "k for KMeans",
        "plot": "Plot",
        "pca_txt": "PCA",
        "extract_md": "Upload a pancreas CT image and mask (NIfTI).",
        "img": "CT image (.nii / .nii.gz)",
        "mask": "Pancreas mask (.nii / .nii.gz)",
        "btn_extract": "Extract features",
        "features": "Extracted features",
        "download": "Download CSV",
        "status": "Status",
        "upload_both": "Upload both files (image and mask).",
        "extracted": "Extracted {n} features for {m} labels.",
        "err": "Error: {e}",
        "compare": "Compare distributions",
        "ml_task": "Task",
        "cls": "Classification (sex)",
        "reg": "Regression (age)",
        "btn_train": "Train model",
        "metrics": "Metrics",
        "importance": "Feature importance",
        "no_patient_data": "Patient data file not found.",
        "missing_data": "Pancreas atlas data files not found:\n{paths}\n\nSet PANCREAS_DATA_DIR or see README.",
        "file_not_found": "Data file not found: {path}\nSet PANCREAS_DATA_DIR or see README.",
        "not_enough_features": "Not enough features",
        "no_data": "No data",
    },
}

if LANG not in T:
    LANG = "ru"


def t(key, **kw):
    s = T[LANG].get(key, key)
    return s.format(**kw) if kw else s


ATLAS = {
    "Контраст (PVP)" if LANG == "ru" else "Contrast (PVP)": os.path.join(
        DATA_DIR, "contrast-enhanced", "parenchymal-organs", "pancreas.xlsx"
    ),
    "Без контраста (NC)" if LANG == "ru" else "Non-contrast (NC)": os.path.join(
        DATA_DIR, "non-contrast-enhanced", "parenchymal-organs", "pancreas.xlsx"
    ),
}

PATIENT_DATA_PATHS = [
    os.path.join(DATA_DIR, "Patient level data.xlsx"),
    os.path.join(BASE_DIR, "Patient level data.xlsx"),
]


def _missing_data_message():
    missing = [p for p in ATLAS.values() if not os.path.exists(p)]
    if not missing:
        return None
    return t("missing_data", paths="\n".join(f"  - {p}" for p in missing))


def to_path(x):
    if x is None:
        return None
    if isinstance(x, str):
        return x
    return getattr(x, "name", None)


def load_atlas(mode):
    path = ATLAS[mode]
    if not os.path.exists(path):
        raise FileNotFoundError(t("file_not_found", path=path))
    return pd.read_excel(path)


def load_patient_data():
    for p in PATIENT_DATA_PATHS:
        if os.path.exists(p):
            return pd.read_excel(p)
    raise FileNotFoundError(t("no_patient_data"))


# cache
_ATLAS_CACHE = {}


def cached_atlas(mode):
    if mode not in _ATLAS_CACHE:
        _ATLAS_CACHE[mode] = load_atlas(mode)
    return _ATLAS_CACHE[mode]


def eda_summary(mode):
    df = cached_atlas(mode)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    info = []
    info.append(f"{t('mode')}: {mode}")
    info.append(f"{df.shape[0]} patients x {df.shape[1]} columns")
    info.append(f"numeric features: {len(num_cols)}")
    info.append(f"missing values: {int(df.isna().sum().sum())}")
    info.append("")
    info.append("first 12 columns:")
    info.append(", ".join(df.columns[:12].tolist()))
    info.append("")
    info.append("descriptive stats (first 25 features):")
    info.append(df[num_cols[:25]].describe().T.to_string())
    return "\n".join(info)


def feature_list(mode):
    df = cached_atlas(mode)
    feats = [c for c in df.columns if c != "Id"]
    return gr.update(choices=feats, value=feats[0] if feats else None)


def plot_hist(mode, feature):
    if not feature:
        return None
    df = cached_atlas(mode)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df[feature].dropna(), kde=True, ax=ax, color="#4C78A8")
    ax.set_title(f"{t('feature')}: {feature}")
    ax.set_xlabel(feature)
    fig.tight_layout()
    return fig


def pca_plot(mode):
    df = cached_atlas(mode)
    X = df.drop(columns=["Id"], errors="ignore").select_dtypes(include=[np.number]).fillna(0)
    if X.shape[1] < 2:
        return None, t("not_enough_features")
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(Z[:, 0], Z[:, 1], alpha=0.6, s=20, c="#4C78A8")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.set_title("PCA")
    fig.tight_layout()
    txt = f"explained variance PC1+PC2: {pca.explained_variance_ratio_.sum() * 100:.1f}%"
    return fig, txt


def cluster_plot(mode, k):
    df = cached_atlas(mode)
    X = df.drop(columns=["Id"], errors="ignore").select_dtypes(include=[np.number]).fillna(0)
    if X.shape[1] < 2:
        return None
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=int(k), n_init=10, random_state=42)
    labels = km.fit_predict(Xs)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", alpha=0.6, s=20)
    ax.set_title(f"KMeans (k={int(k)})")
    fig.tight_layout()
    return fig


def compare_feature(feature):
    if not feature:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#4C78A8", "#F58518"]
    for mode, color in zip(ATLAS.keys(), colors):
        df = cached_atlas(mode)
        sns.kdeplot(df[feature].dropna(), label=mode, ax=ax, color=color, fill=True, alpha=0.25)
    ax.set_title(f"{t('compare')}: {feature}")
    ax.legend()
    fig.tight_layout()
    return fig


def extract_features(image_file, mask_file):
    img_path = to_path(image_file)
    mask_path = to_path(mask_file)
    if not img_path or not mask_path:
        return None, None, t("upload_both")

    tmpdir = tempfile.mkdtemp(prefix="pancreas_")
    try:
        shutil.copyfile(img_path, os.path.join(tmpdir, "image.nii.gz"))
        shutil.copyfile(mask_path, os.path.join(tmpdir, "mask.nii.gz"))
        img_p = os.path.join(tmpdir, "image.nii.gz")
        mask_p = os.path.join(tmpdir, "mask.nii.gz")

        mask_img = sitk.ReadImage(mask_p)
        arr = sitk.GetArrayFromImage(mask_img)
        labels = sorted([int(x) for x in np.unique(arr) if x != 0])
        if not labels:
            labels = [1]

        extractor = featureextractor.RadiomicsFeatureExtractor()
        extractor.settings["binWidth"] = 25

        rows = []
        for lab in labels:
            try:
                res = extractor.execute(img_p, mask_p, label=lab)
                row = {"label": lab}
                for k, v in res.items():
                    if not str(k).startswith("diagnostics_"):
                        row[str(k)] = v
                rows.append(row)
            except Exception as e:
                rows.append({"label": lab, "error": str(e)})

        df = pd.DataFrame(rows)
        out_csv = os.path.join(tmpdir, "pancreas_features.csv")
        df.to_csv(out_csv, index=False)
        msg = t("extracted", n=df.shape[1] - 1, m=len(labels))
        return df, out_csv, msg
    except Exception as e:
        return None, None, t("err", e=e)


def train_model(mode, task):
    df = cached_atlas(mode)
    try:
        pdata = load_patient_data()
    except FileNotFoundError:
        return t("no_patient_data"), None
    merged = df.merge(pdata, left_on="Id", right_on="Patient Number ID", how="inner")
    if merged.empty:
        return t("no_data"), None

    drop_cols = ["Id", "Patient Number ID", "Sex", "Age"]
    X = merged.drop(columns=[c for c in drop_cols if c in merged.columns], errors="ignore")
    X = X.select_dtypes(include=[np.number]).fillna(0)

    if task == "classification":
        y = merged["Sex"].astype(str)
        model = RandomForestClassifier(n_estimators=200, random_state=42)
    else:
        y = merged["Age"]
        model = RandomForestRegressor(n_estimators=200, random_state=42)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    if task == "classification":
        acc = accuracy_score(yte, pred)
        f1 = f1_score(yte, pred, average="weighted")
        metrics = f"Accuracy: {acc:.3f}\nF1 (weighted): {f1:.3f}\n\n{classification_report(yte, pred)}"
    else:
        mae = mean_absolute_error(yte, pred)
        r2 = r2_score(yte, pred)
        metrics = f"MAE: {mae:.3f}\nR2: {r2:.3f}"

    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(6, 6))
    importances[::-1].plot.barh(ax=ax, color="#4C78A8")
    ax.set_title(t("importance"))
    fig.tight_layout()
    return metrics, fig


# ---------- UI ----------

MODES = list(ATLAS.keys())

with gr.Blocks(title=t("title")) as demo:
    gr.Markdown(f"# {t('title')}\n{t('subtitle')}")

    with gr.Tab(t("tab_eda")):
        mode = gr.Radio(MODES, value=MODES[0], label=t("mode"))
        btn_summary = gr.Button(t("btn_summary"))
        out_text = gr.Textbox(lines=22, label=t("summary"))
        btn_summary.click(eda_summary, inputs=mode, outputs=out_text)

        feature_dd = gr.Dropdown(choices=[], label=t("feature"))
        mode.change(feature_list, inputs=mode, outputs=feature_dd)
        demo.load(feature_list, inputs=mode, outputs=feature_dd)

        with gr.Row():
            btn_hist = gr.Button(t("btn_hist"))
            btn_pca = gr.Button(t("btn_pca"))
            btn_clust = gr.Button(t("btn_clust"))
        k_slider = gr.Slider(2, 8, step=1, value=3, label=t("k"))
        plot_out = gr.Plot(label=t("plot"))
        pca_txt = gr.Textbox(label=t("pca_txt"))
        btn_hist.click(plot_hist, inputs=[mode, feature_dd], outputs=plot_out)
        btn_pca.click(pca_plot, inputs=mode, outputs=[plot_out, pca_txt])
        btn_clust.click(cluster_plot, inputs=[mode, k_slider], outputs=plot_out)

    with gr.Tab(t("tab_extract")):
        gr.Markdown(t("extract_md"))
        img_in = gr.File(label=t("img"), file_types=[".nii", ".nii.gz"])
        mask_in = gr.File(label=t("mask"), file_types=[".nii", ".nii.gz"])
        btn_ext = gr.Button(t("btn_extract"))
        feat_df = gr.Dataframe(label=t("features"))
        feat_file = gr.File(label=t("download"))
        status = gr.Textbox(label=t("status"))
        btn_ext.click(extract_features, inputs=[img_in, mask_in],
                      outputs=[feat_df, feat_file, status])

    with gr.Tab(t("tab_compare")):
        feat_dd2 = gr.Dropdown(choices=[], label=t("feature"))
        demo.load(lambda: feature_list(MODES[0]), outputs=feat_dd2)
        btn_cmp = gr.Button(t("compare"))
        cmp_plot = gr.Plot()
        btn_cmp.click(compare_feature, inputs=feat_dd2, outputs=cmp_plot)

    with gr.Tab(t("tab_ml")):
        ml_mode = gr.Radio(MODES, value=MODES[0], label=t("mode"))
        task_radio = gr.Radio(
            [("classification", t("cls")), ("regression", t("reg"))],
            value="classification", label=t("ml_task"),
        )
        btn_train = gr.Button(t("btn_train"))
        metrics_out = gr.Textbox(lines=15, label=t("metrics"))
        imp_plot = gr.Plot(label=t("importance"))
        btn_train.click(train_model, inputs=[ml_mode, task_radio],
                        outputs=[metrics_out, imp_plot])

if __name__ == "__main__":
    msg = _missing_data_message()
    if msg:
        print(msg)
    demo.launch(server_name="0.0.0.0", server_port=PORT, share=False)
