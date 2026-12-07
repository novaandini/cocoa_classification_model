import base64
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="CocoaMicro · YOLO26n-CLS",
    page_icon="🍫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Static paths untuk kedua model (default: model_cocoa)
MODEL_PATHS = {
    "model_cocoa": {
        "weights": Path("runs/classify/model_cocoa/weights/best.pt"),
        "results": Path("runs/classify/model_cocoa/results.csv"),
    },
    "old_model_cocoa": {
        "weights": Path("runs/classify/old_model_cocoa/weights/best.pt"),
        "results": Path("runs/classify/old_model_cocoa/results.csv"),
    },
}
DEFAULT_MODEL = "model_cocoa"

# Gambar hero: letakkan foto kebun kakao di assets/hero.jpg untuk tampilan terbaik
HERO_IMAGE_CANDIDATES = [
    Path("assets/hero.jpg"),
    Path("assets/hero.png"),
    Path("test/Buah Sehat/1.jpg"),
    Path("train/Buah Sehat/1.jpg"),
]
CLASS_DESCRIPTIONS = {
    "Buah Sehat": "Healthy cocoa pod with normal skin color and no visible pest or fungal damage.",
    "Busuk Buah": "Cocoa pod showing signs of pod rot (Phytophthora), with dark necrotic lesions.",
    "Helopeltis": "Cocoa pod with Helopeltis spp. feeding punctures and dark spots on the skin.",
    "PBK": "Cocoa Pod Borer (Conopomorpha cramerella) infestation symptoms.",
}
NAV_ITEMS = [
    ("Dashboard", ":material/dashboard:"),
    ("Image Classification", ":material/photo_camera:"),
    ("Prediction History", ":material/history:"),
    ("About Model", ":material/tune:"),
]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def find_weights(model_name: str = DEFAULT_MODEL) -> Path | None:
    """Ambil path static best.pt untuk model yang dipilih (default: model_cocoa)."""
    weights_path = MODEL_PATHS[model_name]["weights"]
    return weights_path if weights_path.exists() else None


def image_to_data_uri(path: Path) -> str | None:
    if not path.exists():
        return None
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


@st.cache_resource
def load_yolo_model(weights_path: str):
    from ultralytics import YOLO

    return YOLO(weights_path)


def go_to(page: str) -> None:
    st.session_state.page = page


def init_state() -> None:
    st.session_state.setdefault("page", "Dashboard")
    st.session_state.setdefault("history", [])


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --cocoa: #71492C;
            --cocoa-dark: #5E3B23;
            --cream: #FAF6F0;
            --line: #E8DFD3;
            --ink: #2D2118;
            --muted: #7A6A5C;
        }
        .stApp { background-color: var(--cream); color: var(--ink); }
        header[data-testid="stHeader"] { background: transparent; }
        #MainMenu, footer { visibility: hidden; }
        .block-container {
            padding: 2.2rem 2.6rem 2.5rem 2.6rem;
            max-width: 1100px;
        }

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid var(--line);
            min-width: 250px !important;
            max-width: 250px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 0.6rem;
        }
        .brand-row { display: flex; align-items: center; gap: 12px; margin: 0 0 1.1rem 0.15rem; }
        .brand-icon {
            width: 40px; height: 40px; border-radius: 11px; background: var(--cocoa);
            display: flex; align-items: center; justify-content: center; color: #fff; flex-shrink: 0;
        }
        .brand-title { font-size: 17px; font-weight: 700; color: var(--ink); line-height: 1.15; }
        .brand-sub { font-size: 11.5px; color: #8A796B; letter-spacing: 0.02em; }

        section[data-testid="stSidebar"] .stButton { margin-bottom: -0.55rem; }
        section[data-testid="stSidebar"] .stButton > button {
            justify-content: flex-start;
            border: none;
            border-radius: 10px;
            padding: 0.5rem 0.85rem;
            font-size: 14px;
            font-weight: 500;
            box-shadow: none;
        }
        section[data-testid="stSidebar"] .stButton > button div { justify-content: flex-start; }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            background-color: var(--cocoa); color: #fff;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
            background-color: var(--cocoa-dark); color: #fff;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
            background-color: transparent; color: #3D2E22;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #F4EDE3; color: var(--ink);
        }

        .sidebar-profile {
            position: fixed;
            bottom: 1.3rem;
            width: 210px;
            padding-top: 1rem;
            border-top: 1px solid var(--line);
            display: flex; align-items: center; gap: 10px;
        }
        .avatar {
            width: 36px; height: 36px; border-radius: 50%;
            background: linear-gradient(135deg, #A47148, #5A3820);
            color: #fff; display: flex; align-items: center; justify-content: center;
            font-weight: 600; font-size: 13px; flex-shrink: 0;
        }
        .profile-name { font-size: 13.5px; font-weight: 600; color: var(--ink); line-height: 1.2; }
        .profile-role { font-size: 11.5px; color: #8A796B; }

        /* ---------- Hero card (keyed container) ---------- */
        .st-key-hero {
            background: #FFFFFF;
            border: 1px solid var(--line);
            border-radius: 18px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(45, 33, 24, 0.03);
        }
        .st-key-hero [data-testid="stHorizontalBlock"] { gap: 0; }
        .st-key-hero [data-testid="stColumn"]:first-child {
            padding: 2.4rem 2.2rem;
            align-self: center;
        }
        .hero-title {
            font-size: 38px; font-weight: 800; color: var(--ink);
            line-height: 1.12; margin: 0 0 0.8rem 0; padding: 0;
        }
        .hero-desc { font-size: 14.5px; color: var(--muted); line-height: 1.55; margin: 0 0 0.4rem 0; max-width: 320px; }
        .hero-img {
            width: 100%; height: 300px; object-fit: cover; display: block;
        }
        .hero-img-placeholder {
            height: 300px; display: flex; align-items: center; justify-content: center;
            background: linear-gradient(135deg, #5C3D28, #8A603B); color: var(--cream); font-weight: 600;
        }
        .st-key-hero .stButton > button,
        .st-key-cta .stButton > button {
            background-color: var(--cocoa);
            color: #fff;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1.25rem;
            font-size: 14px;
            font-weight: 600;
        }
        .st-key-hero .stButton > button:hover,
        .st-key-cta .stButton > button:hover { background-color: var(--cocoa-dark); color: #fff; }

        /* ---------- Steps, divider, cards ---------- */
        .step-num { font-size: 12px; color: #9A8A7B; margin-bottom: 0.3rem; }
        .step-title { font-size: 15px; font-weight: 700; color: var(--ink); margin-bottom: 0.25rem; }
        .step-desc { font-size: 13px; color: var(--muted); line-height: 1.45; }
        .warm-divider { border: none; border-top: 1px solid var(--line); margin: 1.6rem 0 1.4rem 0; }

        .metric-card {
            background: #FFFFFF;
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            min-height: 112px;
        }
        .metric-label { font-size: 12.5px; color: var(--muted); margin-bottom: 0.45rem; }
        .metric-value { font-size: 22px; font-weight: 700; color: var(--ink); margin-bottom: 0.3rem; }
        .metric-sub { font-size: 12px; color: #8A796B; }

        .page-title { font-size: 28px; font-weight: 800; color: var(--ink); margin: 0 0 0.2rem 0; }
        .page-sub { font-size: 14px; color: var(--muted); margin-bottom: 1.4rem; }
        .content-card {
            background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px;
            padding: 1.3rem 1.5rem; margin-bottom: 1.2rem; line-height: 1.8; font-size: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Layout pieces
# ----------------------------------------------------------------------------
def metric_card(label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-row">
                <div class="brand-icon">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <ellipse cx="12" cy="12" rx="6" ry="9"></ellipse>
                        <path d="M12 4c-1.5 2.5-1.5 13.5 0 16"></path>
                    </svg>
                </div>
                <div>
                    <div class="brand-title">CocoaMicro</div>
                    <div class="brand-sub">YOLO26n-CLS</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for name, icon in NAV_ITEMS:
            st.button(
                name,
                key=f"nav_{name}",
                icon=icon,
                type="primary" if st.session_state.page == name else "secondary",
                use_container_width=True,
                on_click=go_to,
                args=(name,),
            )

        st.markdown(
            """
            <div class="sidebar-profile">
                <div class="avatar">EV</div>
                <div>
                    <div class="profile-name">Elena Vance</div>
                    <div class="profile-role">Lead Agronomist</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def render_dashboard(weights: Path | None) -> None:
    hero_uri = next((uri for p in HERO_IMAGE_CANDIDATES if (uri := image_to_data_uri(p))), None)

    with st.container(key="hero"):
        left, right = st.columns([1.05, 1])
        with left:
            st.markdown(
                """
                <h1 class="hero-title">Welcome to<br>CocoaMicro</h1>
                <p class="hero-desc">AI-powered cocoa fruit image classification for smarter agricultural insights.</p>
                """,
                unsafe_allow_html=True,
            )
            st.button("Start Classification", key="hero_cta", on_click=go_to, args=("Image Classification",))
        with right:
            if hero_uri:
                st.markdown(f'<img class="hero-img" src="{hero_uri}" alt="Cocoa pods">', unsafe_allow_html=True)
            else:
                st.markdown('<div class="hero-img-placeholder">Cocoa Fruit Preview</div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 1.6rem'></div>", unsafe_allow_html=True)

    steps = [
        ("01", "Upload Cocoa Image", "Upload a JPG, JPEG, or PNG photo of a cocoa fruit."),
        ("02", "AI Image Analysis", "YOLO26n-CLS analyzes the 224 × 224 px image."),
        ("03", "View Classification Results", "See the predicted class and confidence score."),
    ]
    for col, (num, title, desc) in zip(st.columns(3, gap="large"), steps):
        with col:
            st.markdown(
                f'<div class="step-num">{num}</div><div class="step-title">{title}</div>'
                f'<div class="step-desc">{desc}</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="warm-divider">', unsafe_allow_html=True)

    history = st.session_state.history
    latest = history[0] if history else None
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        metric_card(
            "Total Predictions",
            str(len(history)) if history else "—",
            "Predictions in this session" if history else "Pending backend sync",
        )
    with m2:
        metric_card(
            "Recent Predictions",
            latest["Class"] if latest else "—",
            f"Confidence {latest['Confidence']}" if latest else "No records yet",
        )
    with m3:
        metric_card(
            "Model Information",
            "YOLO26n-CLS",
            "Ultralytics YOLO · 224 × 224 px" if weights else "Model not trained yet",
        )


def render_classification(weights: Path | None) -> None:
    page_header("Image Classification", "Upload a cocoa fruit photo to classify it with YOLO26n-CLS.")

    if weights is None:
        st.warning("No trained model found in `runs/`. Run the training cell in `model.ipynb` to create `best.pt`.")

    uploaded = st.file_uploader("Upload Cocoa Image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return

    image = Image.open(uploaded).convert("RGB")
    col_img, col_res = st.columns([1, 1.1], gap="large")

    with col_img:
        st.image(image, caption=uploaded.name, use_container_width=True)

    with col_res:
        if weights is None:
            st.info("Inference will run once trained weights (`best.pt`) are available.")
            return

        with st.spinner("Analyzing image..."):
            model = load_yolo_model(str(weights))
            result = model.predict(source=image, imgsz=224, verbose=False)[0]

        probs = result.probs
        names = result.names
        top_class = names[int(probs.top1)]
        top_conf = float(probs.top1conf.item()) * 100

        metric_card("Predicted Class", top_class, f"Confidence {top_conf:.2f}%")
        st.markdown("<div style='height: 0.8rem'></div>", unsafe_allow_html=True)
        if top_class in CLASS_DESCRIPTIONS:
            st.caption(CLASS_DESCRIPTIONS[top_class])

        prob_df = pd.DataFrame(
            {
                "Class": [names[i] for i in range(len(probs.data))],
                "Confidence (%)": [round(float(p) * 100, 2) for p in probs.data.tolist()],
            }
        ).set_index("Class")
        st.bar_chart(prob_df, color="#71492C", horizontal=True)

    record_key = f"{uploaded.name}_{uploaded.size}"
    if not st.session_state.history or st.session_state.history[0]["_key"] != record_key:
        st.session_state.history.insert(
            0,
            {
                "_key": record_key,
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "File": uploaded.name,
                "Class": top_class,
                "Confidence": f"{top_conf:.2f}%",
            },
        )


def render_history() -> None:
    page_header("Prediction History", "Cocoa fruit classifications made during this session.")

    if not st.session_state.history:
        st.info("No records yet. Open **Image Classification** to analyze an image.")
        return

    df = pd.DataFrame(st.session_state.history).drop(columns=["_key"])
    st.dataframe(df, use_container_width=True, hide_index=True)

    with st.container(key="cta"):
        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()


def load_results_csv(csv_path: Path) -> pd.DataFrame | None:
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    if "epoch" in df.columns:
        df = df.set_index("epoch")
    return df


def render_model_metrics_section(model_name: str, csv_path: Path) -> pd.DataFrame | None:
    st.markdown(f"### {model_name}")
    df = load_results_csv(csv_path)
    if df is None:
        st.info(f"File `{csv_path.as_posix()}` not found.")
        return None

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Loss per Epoch**")
        loss_cols = {c: c.replace("/loss", " loss").title() for c in ("train/loss", "val/loss") if c in df.columns}
        if loss_cols:
            st.line_chart(
                df[list(loss_cols)].rename(columns=loss_cols),
                color=["#71492C", "#D9A066"][: len(loss_cols)],
            )
        else:
            st.info(f"No loss columns found in `{csv_path.as_posix()}`.")

    with c2:
        st.markdown("**Validation Accuracy per Epoch (%)**")
        acc_cols = {
            c: label
            for c, label in (("metrics/accuracy_top1", "Top-1 (%)"), ("metrics/accuracy_top5", "Top-5 (%)"))
            if c in df.columns
        }
        if acc_cols:
            acc_df = (df[list(acc_cols)] * 100).rename(columns=acc_cols)
            if "Top-1 (%)" in acc_df.columns:
                best_val = acc_df["Top-1 (%)"].max()
                best_epoch = acc_df["Top-1 (%)"].idxmax()
                st.caption(f"Best Top-1 Accuracy: **{best_val:.2f}%** (Epoch {int(best_epoch)})")
            st.line_chart(acc_df, color=["#71492C", "#7FA36B"][: len(acc_cols)])
        else:
            st.info(f"No accuracy columns found in `{csv_path.as_posix()}`.")

    return df


def render_about(weights: Path | None) -> None:
    page_header("About Model", "Architecture, classes, and training progress.")

    class_list = ", ".join(CLASS_DESCRIPTIONS)
    status = f"<code>{weights.as_posix()}</code>" if weights else "Not trained yet"
    st.markdown(
        f"""
        <div class="content-card">
            <strong>Default Model:</strong> {DEFAULT_MODEL} (Ultralytics YOLO26n-CLS)<br>
            <strong>Input size:</strong> 224 × 224 px<br>
            <strong>Classes ({len(CLASS_DESCRIPTIONS)}):</strong> {class_list}<br>
            <strong>Active Weights:</strong> {status}
        </div>
        """,
        unsafe_allow_html=True,
    )

    new_df = render_model_metrics_section("model_cocoa", MODEL_PATHS["model_cocoa"]["results"])
    st.markdown('<hr class="warm-divider">', unsafe_allow_html=True)
    old_df = render_model_metrics_section("old_model_cocoa", MODEL_PATHS["old_model_cocoa"]["results"])

    if (
        old_df is not None
        and new_df is not None
        and "metrics/accuracy_top1" in old_df.columns
        and "metrics/accuracy_top1" in new_df.columns
    ):
        st.markdown('<hr class="warm-divider">', unsafe_allow_html=True)
        st.markdown("### Top-1 Accuracy Comparison (%)")
        comp_df = pd.concat(
            [
                (old_df["metrics/accuracy_top1"] * 100).rename("old_model_cocoa"),
                (new_df["metrics/accuracy_top1"] * 100).rename("model_cocoa"),
            ],
            axis=1,
        )
        st.line_chart(comp_df, color=["#D9A066", "#71492C"])


# ----------------------------------------------------------------------------
def main() -> None:
    init_state()
    inject_css()
    render_sidebar()

    weights = find_weights()
    page = st.session_state.page
    if page == "Dashboard":
        render_dashboard(weights)
    elif page == "Image Classification":
        render_classification(weights)
    elif page == "Prediction History":
        render_history()
    else:
        render_about(weights)


main()
