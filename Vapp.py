import html
import io
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from matplotlib import colormaps
from PIL import Image, ImageOps

from model_defs import EVAL_CROP, EVAL_TF, MODEL_LABELS, build_model, cam_layer, gradcam, parse_class

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

BASE = Path(__file__).resolve().parent
CKPT, BENCH, PERCLS = BASE / "best_model_checkpoint.pth", BASE / "benchmark_results.json", BASE / "per_class_metrics.json"
SAMPLE_DIR = BASE / "sample_images"
IMG_EXT = {".jpg", ".jpeg", ".png"}
GREEN, BLUE, GRAY = "#16A34A", "#0EA5E9", "#8A948E"
TEAM = ["Abdulrahman Adel Ramadan Saeed", "Ismail Naeem Ismail Al-Bahrawi", "Abdullah Hisham Muhammad Khater",
        "Ali Muhammad Abdul Salam Abdul Moneim", "Ahmed Eid"]

st.markdown("""<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stDecoration"] {display: none;}
.block-container {padding-top: 1.6rem; max-width: 1280px;}
.hero {border: 1px solid rgba(22,163,74,.40); border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
       background: linear-gradient(135deg, rgba(22,163,74,.22), rgba(14,165,233,.08) 60%, rgba(22,163,74,.04));}
.hero-title {font-size: 2.3rem; font-weight: 800; letter-spacing: -.5px; line-height: 1.15;}
.hero-ar {font-size: 1.15rem; opacity: .85; margin-top: 4px; font-weight: 500;}
.badges {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px;}
.badge {border: 1px solid rgba(22,163,74,.45); background: rgba(22,163,74,.14); border-radius: 999px;
        padding: 4px 12px; font-size: .82rem; font-weight: 600;}
.card {border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07); border-radius: 14px;
       padding: 16px 18px; height: 100%; margin-bottom: 10px;}
.card h4 {margin: 0 0 6px 0; font-size: 1.02rem;}
.card p, .card li {font-size: .9rem; opacity: .88; margin: 0;}
.card ul {padding-left: 18px; margin: 6px 0 0 0;}
.num {display: inline-flex; width: 28px; height: 28px; border-radius: 50%; align-items: center; justify-content: center;
      background: #16A34A; color: #fff; font-weight: 700; margin-right: 8px;}
.status {display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: .85rem; color: #fff;}
.ok {background: #16A34A;} .bad {background: #DC2626;} .warn {background: #D97706;}
.kv {display: flex; gap: 32px; flex-wrap: wrap; margin-top: 12px;}
.kv span {display: block; font-size: .72rem; opacity: .65; text-transform: uppercase; letter-spacing: .6px;}
.kv b {font-size: 1.3rem;}
.member {padding: 6px 0; border-bottom: 1px dashed rgba(128,128,128,.25); font-size: .88rem;}
</style>""", unsafe_allow_html=True)


def block(s):  # يمنع Markdown من تحويل الـ HTML المتشاف لـ code block
    return "".join(line.strip() for line in s.splitlines())


def esc(s):
    return html.escape(str(s))


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = build_model(ck["arch_name"], ck["num_classes"], pretrained=False)
    model.load_state_dict(ck["model_state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)  # Grad-CAM محتاج gradient للـ feature map بس
    return model.eval(), ck


@st.cache_data(show_spinner="Analyzing leaf…", max_entries=32)
def analyze(img_bytes):
    model, ck = load_model()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes))).convert("RGB")
    crop, x = EVAL_CROP(img), EVAL_TF(img).unsqueeze(0)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].numpy()
    ms = (time.perf_counter() - t0) * 1000
    cam, _ = gradcam(model, x, cam_layer(model, ck["arch_name"]))  # برّه no_grad عشان الـ backward
    return np.asarray(crop), probs, cam, ms


def overlay(crop, cam, alpha, cmap):
    heat = colormaps[cmap](cam)[..., :3]
    return ((1 - alpha) * crop / 255.0 + alpha * heat).clip(0, 1).astype(np.float32)


def new_fig(*a, **k):
    fig, ax = plt.subplots(*a, **k)
    fig.patch.set_alpha(0)
    for x in np.atleast_1d(ax):
        x.set_facecolor("none"); x.grid(axis="y", alpha=.2)
        for s in ("top", "right"): x.spines[s].set_visible(False)
        for s in ("left", "bottom"): x.spines[s].set_color(GRAY)
        x.tick_params(colors=GRAY); x.title.set_color(GRAY); x.yaxis.label.set_color(GRAY)
    return fig, ax


if not CKPT.exists():
    st.error("`best_model_checkpoint.pth` not found next to Vapp.py. Run the notebook and copy the file from `plant_outputs/`.")
    st.stop()

model, ck = load_model()
class_names, tm = ck["class_names"], ck["test_metrics"]
arch_label = MODEL_LABELS[ck["arch_name"]]
bench = pd.DataFrame(json.loads(BENCH.read_text())) if BENCH.exists() else None
SAMPLES = sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in IMG_EXT) if SAMPLE_DIR.exists() else []
st.session_state.setdefault("history", [])

# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.markdown("### 🌿 Active Model")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    st.markdown(block(f"""<div class="card"><h4>{esc(arch_label)}</h4>
        <p>{n_params:.1f} M parameters · {ck['num_classes']} classes<br>Test Acc {tm['Test Acc'] * 100:.2f}% · Macro-F1 {tm['F1'] * 100:.2f}%<br>
        Input: Resize 256 → CenterCrop {ck['img_size']}</p></div>"""), unsafe_allow_html=True)
    st.markdown("### ⚙️ Settings")
    thr = st.slider("Low-confidence threshold (%)", 0, 100, 80, key="thr")
    alpha = st.slider("Grad-CAM opacity", 0.0, 1.0, 0.40, 0.05, key="alpha")
    cmap = st.selectbox("Grad-CAM colormap", ["jet", "inferno", "turbo"], key="cmap")
    st.markdown("### 👥 Team")
    st.markdown("".join(f'<div class="member">{esc(m)}</div>' for m in TEAM), unsafe_allow_html=True)

# ---------------------------------------------------------------- Hero
badges = [f"Model · {arch_label}", f"Test Acc · {tm['Test Acc'] * 100:.2f}%", f"Macro-F1 · {tm['F1'] * 100:.2f}%",
          f"Top-3 · {tm['Top-3'] * 100:.2f}%", f"{ck['num_classes']} classes"]
st.markdown(block(f"""<div class="hero"><div class="hero-title">🌿 Plant Disease Detection</div>
    <div class="hero-ar" dir="rtl">كشف أمراض النباتات بالذكاء الاصطناعي</div>
    <div class="badges">{''.join(f'<span class="badge">{esc(b)}</span>' for b in badges)}</div></div>"""), unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔬 Diagnose Leaf", "📊 Model Comparison & Analytics", "🧭 Pipeline & Project Info"])

# ---------------------------------------------------------------- Tab 1
with tab1:
    c_up, c_pick = st.columns([3, 2])
    up = c_up.file_uploader("Upload a leaf image (JPG / PNG)", type=["jpg", "jpeg", "png"], key="upload")
    pick = c_pick.selectbox("…or choose a ready sample", ["—"] + [p.name for p in SAMPLES], key="sample") if SAMPLES else "—"
    if up is not None:
        data, name = up.getvalue(), up.name
    elif pick != "—":
        data, name = (SAMPLE_DIR / pick).read_bytes(), pick
    else:
        data = None

    if data is None:
        st.info("Upload a leaf image or pick a sample to start the diagnosis.")
    else:
        crop, probs, cam, ms = analyze(data)
        top = np.argsort(probs)[::-1][:min(3, len(class_names))]
        plant, cond, healthy = parse_class(class_names[top[0]])
        conf = float(probs[top[0]]) * 100
        status, css = ("Low Confidence", "warn") if conf < thr else (("Healthy", "ok") if healthy else ("Disease", "bad"))

        st.markdown(block(f"""<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
            <div><div style="font-size:.74rem;opacity:.65;letter-spacing:.6px">PLANT</div><div style="font-size:1.6rem;font-weight:800">{esc(plant)}</div></div>
            <span class="status {css}">{status}</span></div>
            <div class="kv"><div><span>Condition</span><b>{esc(cond)}</b></div><div><span>Confidence</span><b>{conf:.1f}%</b></div>
            <div><span>Inference time</span><b>{ms:.0f} ms</b></div></div></div>"""), unsafe_allow_html=True)
        if conf < thr:
            st.warning(f"Confidence is below {thr}% — try a clearer, closer photo of a single leaf.")

        key = (name, len(data))
        if st.session_state.get("last_key") != key:
            st.session_state["last_key"] = key
            st.session_state["history"] = (st.session_state["history"] + [{
                "Time": datetime.now().strftime("%H:%M:%S"), "Image": name, "Plant": plant, "Condition": cond,
                "Confidence (%)": round(conf, 1), "Status": status}])[-5:]

        left, right = st.columns([1.5, 1])
        with left:
            view = st.radio("View", ["Side-by-Side", "Grad-CAM Overlay", "Preprocessed"], horizontal=True, key="view")
            ov = overlay(crop, cam, alpha, cmap)
            if view == "Side-by-Side":
                a, b = st.columns(2)
                a.image(crop, caption="Preprocessed input (224×224)", width=224)
                b.image(ov, caption="Grad-CAM overlay (224×224)", width=224)
            elif view == "Grad-CAM Overlay":
                st.image(ov, caption="Grad-CAM overlay (224×224)", width=224)
            else:
                st.image(crop, caption="Preprocessed input (224×224)", width=224)
        with right:
            st.markdown("##### Top predictions")
            for rank, i in enumerate(top, 1):
                p_i, c_i, _ = parse_class(class_names[i])
                st.markdown(block(f"""<div class="card" style="margin-bottom:2px"><b>#{rank}</b> &nbsp;{esc(p_i)} — {esc(c_i)}
                    <span style="float:right;font-weight:700">{probs[i] * 100:.1f}%</span></div>"""), unsafe_allow_html=True)
                st.progress(float(probs[i]))
            summary = (f"Plant Disease Detection — Diagnosis Summary\nImage: {name}\nModel: {arch_label}\nPlant: {plant}\n"
                       f"Condition: {cond}\nStatus: {status}\nConfidence: {conf:.2f}%\nInference time: {ms:.0f} ms\n\nTop predictions:\n" +
                       "\n".join(f"  {r}. {class_names[i]}: {probs[i] * 100:.2f}%" for r, i in enumerate(top, 1)))
            st.download_button("⬇️ Download Summary (.txt)", summary, file_name="diagnosis_summary.txt")

    if st.session_state["history"]:
        st.markdown("##### Session History (last 5)")
        st.dataframe(pd.DataFrame(st.session_state["history"][::-1]), hide_index=True)

# ---------------------------------------------------------------- Tab 2
with tab2:
    if bench is None:
        st.info("`benchmark_results.json` not found. Copy it from `plant_outputs/` next to Vapp.py.")
    else:
        rows = bench.set_index("Model")
        if {"Custom CNN", "ResNet-50"} <= set(rows.index):
            cu, rn = rows.loc["Custom CNN"], rows.loc["ResNet-50"]
            k1, k2, k3 = st.columns(3)
            k1.metric("Test Accuracy · ResNet-50", f"{rn['Test Acc'] * 100:.2f}%", f"{(rn['Test Acc'] - cu['Test Acc']) * 100:+.2f} pts vs Custom CNN")
            k2.metric("Macro-F1 · ResNet-50", f"{rn['F1'] * 100:.2f}%", f"{(rn['F1'] - cu['F1']) * 100:+.2f} pts vs Custom CNN")
            k3.metric("Parameters · ResNet-50", f"{rn['Params (M)']:.1f} M", f"{rn['Params (M)'] / cu['Params (M)']:.0f}× Custom CNN ({cu['Params (M)']:.2f} M)", delta_color="off")
        st.markdown("##### Benchmark (Val + Test)")
        st.dataframe(bench, hide_index=True)

        c1, c2 = st.columns(2)
        fig, ax = new_fig(figsize=(5.2, 3.4)); x = np.arange(len(bench))
        for off, col, color in ((-.2, "Test Acc", GREEN), (.2, "F1", BLUE)):
            ax.bar_label(ax.bar(x + off, bench[col] * 100, .38, label="Macro-F1" if col == "F1" else "Accuracy", color=color), fmt="%.1f", color=GRAY, fontsize=8)
        ax.set_xticks(x, bench["Model"]); ax.set_ylim(0, 108); ax.set_title("Accuracy vs Macro-F1 (Test, %)"); ax.legend(frameon=False, labelcolor=GRAY)
        c1.pyplot(fig); plt.close(fig)
        fig, ax = new_fig(1, 2, figsize=(5.2, 3.4))
        for a, col, color in zip(ax, ("Size (MB)", "ms/img"), (GREEN, BLUE)):
            a.bar_label(a.bar(bench["Model"], bench[col], color=color), fmt="%.1f", color=GRAY, fontsize=8); a.set_title(col)
        fig.tight_layout(); c2.pyplot(fig); plt.close(fig)

    if PERCLS.exists():
        st.markdown("##### 5 weakest classes (Test F1)")
        pc = pd.DataFrame(json.loads(PERCLS.read_text())).T.sort_values("f1").head(5)
        pc.index = [" — ".join(parse_class(c)[:2]) for c in pc.index]
        st.dataframe(pc.round(3).rename_axis("Class").reset_index(), hide_index=True)

    pngs = {p.name: p for d in (BASE / "plots", BASE) if d.exists() for p in sorted(d.glob("*.png"))}
    if pngs:
        st.markdown("##### Plots gallery")
        cols = st.columns(2)
        for n, (fname, p) in enumerate(pngs.items()):
            cols[n % 2].image(str(p), caption=p.stem.replace("_", " ").title())
    else:
        st.caption("Tip: copy the PNGs from `plant_outputs/` into a `plots/` folder next to Vapp.py to show them here.")

# ---------------------------------------------------------------- Tab 3
with tab3:
    steps = [
        ("Pre-processing & Stratified Split", "PlantVillage · 38 classes · stratified 70/15/15 with seed 42. Separate train/eval datasets: train = RandomResizedCrop + flips + rotation + ColorJitter; eval = Resize 256 → CenterCrop 224 (keeps the leaf aspect ratio)."),
        ("Feature Extraction & Two-Phase Training", "Pretrained ResNet-50. Phase 1: 3 epochs, backbone frozen, head only. Phase 2: 12 epochs fine-tuning with discriminative LR. AdamW + Cosine + label smoothing + mixed precision + EarlyStopping."),
        ("Custom CNN vs ResNet-50 + Optuna", "A 5-block CNN trained from scratch is the baseline that shows the value of transfer learning. Optuna (8 trials, TPE + MedianPruner) tunes ResNet-50. The winner is picked on Val macro-F1; the Test set is used once."),
        ("Grad-CAM Explainability & UI", "Grad-CAM on the last conv block shows where the model looks. One checkpoint (loaded with weights_only) carries class names and metrics, so this UI needs no extra config."),
    ]
    for r in range(0, 4, 2):
        for col, (i, (t, d)) in zip(st.columns(2), list(enumerate(steps, 1))[r:r + 2]):
            col.markdown(block(f'<div class="card" style="min-height:170px"><h4><span class="num">{i}</span>{esc(t)}</h4><p>{esc(d)}</p></div>'), unsafe_allow_html=True)
    st.markdown("##### Limitations & Future Work")
    st.markdown(block("""<div class="card"><ul>
        <li>PlantVillage photos are lab images (single leaf, plain background); accuracy on field photos will be lower.</li>
        <li>Outdoor backgrounds, lighting and multiple leaves per image are not covered by the training data.</li>
        <li>Tomato accounts for 10 of the 38 classes, so the label set is biased toward it; only ~70 images per class are used.</li>
        <li>Future work: field-collected data, test-time augmentation, a lighter model for mobile deployment.</li></ul></div>"""), unsafe_allow_html=True)
