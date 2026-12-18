"""Interactive program for the pancreas.

Built on top of the mAIstro multi-agent framework (radiomics extraction,
exploratory data analysis) and the Radiomics Atlas (RADAPT) pancreas data.

Run:
    python pancreas_app.py
Then open the printed URL in a browser.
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("PANCREAS_DATA_DIR", BASE_DIR)
PORT = int(os.environ.get("PANCREAS_PORT") or os.environ.get("PORT", "7860"))

ATLAS = {
    "Контраст (PVP)": os.path.join(DATA_DIR, "contrast-enhanced", "parenchymal-organs", "pancreas.xlsx"),
    "Без контраста (NC)": os.path.join(DATA_DIR, "non-contrast-enhanced", "parenchymal-organs", "pancreas.xlsx"),
}


def _missing_data_message():
    missing = [p for p in ATLAS.values() if not os.path.exists(p)]
    if not missing:
        return None
    lines = ["Не найдены файлы данных атласа поджелудочной:"]
    for p in missing:
        lines.append(f"  - {p}")
    lines.append("")
    lines.append("Укажите каталог с данными через переменную окружения PANCREAS_DATA_DIR")
    lines.append("или поместите файлы pancreas.xlsx в ожидаемые пути (см. README).")
    return "\n".join(lines)


def to_path(x):
    if x is None:
        return None
    if isinstance(x, str):
        return x
    return getattr(x, "name", None)


def load_atlas(mode):
    path = ATLAS[mode]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Файл данных не найден: {path}\n"
            "Укажите каталог с данными через PANCREAS_DATA_DIR или см. README."
        )
    return pd.read_excel(path)


def eda_summary(mode):
    df = load_atlas(mode)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    info = []
    info.append(f"Режим: {mode}")
    info.append(f"Размер: {df.shape[0]} пациентов x {df.shape[1]} колонок")
    info.append(f"Числовых признаков: {len(num_cols)}")
    info.append(f"Пропусков всего: {int(df.isna().sum().sum())}")
    info.append("")
    info.append("Первые 12 колонок:")
    info.append(", ".join(df.columns[:12].tolist()))
    info.append("")
    info.append("Описательная статистика (первые 25 признаков):")
    info.append(df[num_cols[:25]].describe().T.to_string())
    return "\n".join(info)


def feature_list(mode):
    df = load_atlas(mode)
    feats = [c for c in df.columns if c != "Id"]
    return gr.update(choices=feats, value=feats[0] if feats else None)


def plot_hist(mode, feature):
    if not feature:
        return None
    df = load_atlas(mode)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df[feature].dropna(), kde=True, ax=ax, color="#4C78A8")
    ax.set_title(f"Распределение: {feature}")
    ax.set_xlabel(feature)
    fig.tight_layout()
    return fig


def pca_plot(mode):
    df = load_atlas(mode)
    X = df.drop(columns=["Id"], errors="ignore").select_dtypes(include=[np.number]).fillna(0)
    if X.shape[1] < 2:
        return None, "Недостаточно признаков"
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(Z[:, 0], Z[:, 1], alpha=0.6, s=20, c="#4C78A8")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.set_title("PCA признаков поджелудочной")
    fig.tight_layout()
    txt = f"Объяснённая дисперсия PC1+PC2: {pca.explained_variance_ratio_.sum() * 100:.1f}%"
    return fig, txt


def cluster_plot(mode, k):
    df = load_atlas(mode)
    X = df.drop(columns=["Id"], errors="ignore").select_dtypes(include=[np.number]).fillna(0)
    if X.shape[1] < 2:
        return None
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=int(k), n_init=10, random_state=42)
    labels = km.fit_predict(Xs)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", alpha=0.6, s=20)
    ax.set_title(f"KMeans (k={int(k)}) на признаках поджелудочной")
    fig.tight_layout()
    return fig


def compare_feature(feature):
    if not feature:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    for mode, color in [("Контраст (PVP)", "#4C78A8"), ("Без контраста (NC)", "#F58518")]:
        df = load_atlas(mode)
        sns.kdeplot(df[feature].dropna(), label=mode, ax=ax, color=color, fill=True, alpha=0.25)
    ax.set_title(f"Сравнение NC vs PVP: {feature}")
    ax.legend()
    fig.tight_layout()
    return fig


def extract_features(image_file, mask_file):
    img_path = to_path(image_file)
    mask_path = to_path(mask_file)
    if not img_path or not mask_path:
        return None, None, "Загрузите оба файла (изображение и маску)."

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
        # conservative defaults matching RADAPT harmonisation
        extractor.settings["binWidth"] = 25
        extractor.settings["resampledPixelSpacing"] = [4, 4, 4]

        rows = []
        for lab in labels:
            try:
                res = extractor.execute(img_p, mask_p, label=lab)
                row = {"label": lab}
                for k, v in res.items():
                    if not str(k).startswith("diagnostics_"):
                        row[str(k)] = v
                rows.append(row)
            except Exception as e:  # keep going for other labels
                rows.append({"label": lab, "error": str(e)})

        df = pd.DataFrame(rows)
        out_csv = os.path.join(tmpdir, "pancreas_features.csv")
        df.to_csv(out_csv, index=False)
        msg = f"Извлечено признаков: {df.shape[1] - 1} для {len(labels)} меток."
        return df, out_csv, msg
    except Exception as e:
        return None, None, f"Ошибка: {e}"


with gr.Blocks(title="mAIstro — Поджелудочная железа") as demo:
    gr.Markdown(
        "# Программа для поджелудочной железы\n"
        "На основе фреймворка **mAIstro** (радиомика, EDA) и атласа **Radiomics Atlas (RADAPT)**.\n"
        "Данные: здоровые контроли, 514 (NC) / 389 (PVP) пациентов."
    )

    with gr.Tab("1. Атлас: EDA"):
        mode = gr.Radio(list(ATLAS.keys()), value=list(ATLAS.keys())[0], label="Режим съёмки")
        btn_summary = gr.Button("Показать сводку")
        out_text = gr.Textbox(lines=22, label="Сводка")
        btn_summary.click(eda_summary, inputs=mode, outputs=out_text)

        feature_dd = gr.Dropdown(choices=[], label="Признак для визуализации")
        mode.change(feature_list, inputs=mode, outputs=feature_dd)
        demo.load(feature_list, inputs=mode, outputs=feature_dd)

        with gr.Row():
            btn_hist = gr.Button("Гистограмма")
            btn_pca = gr.Button("PCA")
            btn_clust = gr.Button("Кластеризация")
        k_slider = gr.Slider(2, 8, step=1, value=3, label="k для KMeans")
        plot_out = gr.Plot(label="График")
        pca_txt = gr.Textbox(label="PCA")
        btn_hist.click(plot_hist, inputs=[mode, feature_dd], outputs=plot_out)
        btn_pca.click(pca_plot, inputs=mode, outputs=[plot_out, pca_txt])
        btn_clust.click(cluster_plot, inputs=[mode, k_slider], outputs=plot_out)

    with gr.Tab("2. Извлечение признаков (PyRadiomics)"):
        gr.Markdown("Загрузите КТ-изображение и маску поджелудочной (NIfTI).")
        img_in = gr.File(label="КТ-изображение (.nii / .nii.gz)", file_types=[".nii", ".nii.gz"])
        mask_in = gr.File(label="Маска поджелудочной (.nii / .nii.gz)", file_types=[".nii", ".nii.gz"])
        btn_ext = gr.Button("Извлечь признаки")
        feat_df = gr.Dataframe(label="Извлечённые признаки")
        feat_file = gr.File(label="Скачать CSV")
        status = gr.Textbox(label="Статус")
        btn_ext.click(extract_features, inputs=[img_in, mask_in],
                      outputs=[feat_df, feat_file, status])

    with gr.Tab("3. Сравнение NC vs PVP"):
        feat_dd2 = gr.Dropdown(choices=[], label="Признак")
        demo.load(lambda: feature_list("Контраст (PVP)"), outputs=feat_dd2)
        btn_cmp = gr.Button("Сравнить распределения")
        cmp_plot = gr.Plot()
        btn_cmp.click(compare_feature, inputs=feat_dd2, outputs=cmp_plot)

    with gr.Tab("4. О программе"):
        gr.Markdown(
            "**Источники:**\n"
            "- mAIstro: multi-agent framework for radiomics/DL (Apache 2.0).\n"
            "- Radiomics Atlas (RADAPT): радиомические признаки 53 органов, включая поджелудочную.\n"
            "- PyRadiomics, SimpleITK, scikit-learn, Gradio.\n"
        )


if __name__ == "__main__":
    msg = _missing_data_message()
    if msg:
        print(msg)
    demo.launch(server_name="0.0.0.0", server_port=PORT, share=False)
