from pathlib import Path
import io
import joblib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics import ConfusionMatrixDisplay

# -------------------- CONFIG --------------------
st.set_page_config(
    page_title="X-Ray Intelligence | DSC4019",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "chest_xray"
OUTPUT_DIR = PROJECT_DIR / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"
RESULT_DIR = OUTPUT_DIR / "results"
MODEL_PATH = PROJECT_DIR / "models" / "chest_xray_feature_classifier.joblib"
IMG_SIZE = (224, 224)

# -------------------- THEME --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#eef2ff; --muted:#aab5d2; --panel:#151d35; --line:rgba(159,174,225,.18); --violet:#9b8cff; --cyan:#5eead4; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:radial-gradient(ellipse at 12% 0%,rgba(91,76,180,.30),transparent 34%),radial-gradient(ellipse at 90% 12%,rgba(28,166,177,.16),transparent 28%),linear-gradient(145deg,#090f20 0%,#10182d 52%,#0a1222 100%); color:var(--ink); }
.block-container { max-width:1480px; padding-top:1.7rem; padding-bottom:3rem; }
h1,h2,h3,h4 { font-family:'Manrope',sans-serif!important; color:#f7f8ff!important; letter-spacing:-.025em; }
p, label, .stMarkdown { color:#d9e1f5; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#10182d 0%,#0b1223 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.2rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 10px; border-radius:10px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:rgba(155,140,255,.12); }
[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(30,42,73,.96),rgba(23,31,55,.96)); border:1px solid var(--line); border-radius:18px; padding:17px 19px; box-shadow:0 12px 30px rgba(0,0,0,.13); }
[data-testid="stMetricLabel"] { color:#b8c5e4!important; }
[data-testid="stMetricValue"] { color:#fff!important; font-family:'Manrope',sans-serif; }
.stButton > button, .stDownloadButton > button { background:linear-gradient(100deg,#7565df,#4e83dc); color:white; border:1px solid rgba(255,255,255,.12); border-radius:12px; padding:.62rem 1.1rem; font-weight:700; transition:transform .18s ease,box-shadow .18s ease; box-shadow:0 8px 22px rgba(92,91,210,.22); }
.stButton > button:hover, .stDownloadButton > button:hover { color:white; border-color:#a9a0ff; transform:translateY(-2px); box-shadow:0 12px 28px rgba(92,91,210,.34); }
[data-testid="stFileUploader"] { background:rgba(20,29,52,.8); border:1px dashed rgba(155,140,255,.65); border-radius:16px; padding:13px; }
[data-testid="stImage"] img { border-radius:14px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
[data-testid="stExpander"] { background:rgba(22,31,55,.72); border:1px solid var(--line); border-radius:14px; }
hr { border-color:var(--line); }
.hero { position:relative; overflow:hidden; padding:30px 34px; margin:0 0 26px; border:1px solid rgba(184,190,255,.25); border-radius:24px; background:linear-gradient(112deg,rgba(49,53,112,.96),rgba(27,91,125,.92) 58%,rgba(26,132,133,.86)); box-shadow:0 18px 48px rgba(0,0,0,.22); }
.hero:after { content:' '; position:absolute; width:280px; height:280px; right:-75px; top:-145px; border:1px solid rgba(255,255,255,.18); border-radius:50%; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
.hero-kicker { color:#bffcf0; font-size:.73rem; font-weight:800; letter-spacing:.18em; text-transform:uppercase; margin-bottom:10px; }
.hero h1 { font-size:clamp(1.8rem,3vw,2.65rem); line-height:1.12; margin:0 0 10px; }
.hero p { color:#e1efff; margin:0; max-width:850px; font-size:1rem; }
.hero-tags { display:flex; gap:9px; flex-wrap:wrap; margin-top:19px; }
.hero-tag { display:inline-block; padding:6px 11px; border-radius:999px; border:1px solid rgba(255,255,255,.25); background:rgba(9,20,42,.18); color:#f2fbff; font-size:.76rem; font-weight:600; }
.card { background:linear-gradient(145deg,rgba(27,38,67,.92),rgba(19,28,50,.94)); border:1px solid var(--line); border-radius:18px; padding:20px; margin-bottom:13px; box-shadow:0 10px 28px rgba(0,0,0,.12); min-height:118px; }
.card h4 { margin:.35rem 0 .45rem; }
.small-muted { color:var(--muted)!important; font-size:.91rem; }
.section-kicker { color:var(--cyan); text-transform:uppercase; font-size:.72rem; font-weight:800; letter-spacing:.15em; }
.notice { background:rgba(121,91,33,.18); border:1px solid rgba(241,190,89,.38); border-left:4px solid #e9b85d; padding:13px 16px; border-radius:12px; color:#ffe9b7; }
[data-testid="stAlert"] { border-radius:14px; }
@media (max-width: 700px) { .block-container {padding-left:1rem;padding-right:1rem;} .hero {padding:23px 21px;} }
</style>
""", unsafe_allow_html=True)

# -------------------- IMAGE HELPERS --------------------
def to_gray(uploaded_file):
    pil = Image.open(uploaded_file).convert("RGB")
    rgb = np.array(pil)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return rgb, gray

def extract_texture_features(image):
    quantized = (image // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantized, distances=[1, 3],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=32, symmetric=True, normed=True
    )
    return {
        "Contrast": float(graycoprops(glcm, "contrast").mean()),
        "Homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
        "Energy": float(graycoprops(glcm, "energy").mean()),
        "Correlation": float(graycoprops(glcm, "correlation").mean())
    }

def extract_shape_features(image):
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"Area": 0.0, "Perimeter": 0.0, "Circularity": 0.0, "Aspect Ratio": 0.0}
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    return {
        "Area": area,
        "Perimeter": perimeter,
        "Circularity": float(4 * np.pi * area / (perimeter ** 2)) if perimeter else 0.0,
        "Aspect Ratio": float(w / h) if h else 0.0
    }

def extract_intensity_features(image):
    return {
        "Mean Intensity": float(np.mean(image)),
        "Standard Deviation": float(np.std(image)),
        "Minimum Intensity": float(np.min(image)),
        "Maximum Intensity": float(np.max(image)),
        "Median Intensity": float(np.median(image))
    }

def feature_row(gray):
    resized = cv2.resize(gray, IMG_SIZE)
    row = {
        **extract_texture_features(resized),
        **extract_shape_features(resized),
        **extract_intensity_features(resized)
    }
    return pd.DataFrame([row]), resized

def dft_spectrum(gray):
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    shifted = np.fft.fftshift(dft)
    magnitude = cv2.magnitude(shifted[:, :, 0], shifted[:, :, 1])
    return np.log(magnitude + 1)

def frequency_filter(gray, mode="Low-pass", radius=30):
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols, 2), np.uint8)
    cv2.circle(mask, (ccol, crow), int(radius), (1, 1), -1)
    if mode == "High-pass":
        mask = 1 - mask
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    shifted = np.fft.fftshift(dft)
    filtered = shifted * mask
    inverse = cv2.idft(np.fft.ifftshift(filtered))
    magnitude = cv2.magnitude(inverse[:, :, 0], inverse[:, :, 1])
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def segmentation_outputs(gray):
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)
    edges = cv2.Canny(gray, 80, 160)
    kernel = np.ones((3, 3), np.uint8)
    return {
        "Otsu threshold": otsu,
        "Adaptive threshold": adaptive,
        "Canny edges": edges,
        "Erosion": cv2.erode(otsu, kernel, iterations=1),
        "Dilation": cv2.dilate(otsu, kernel, iterations=1),
        "Opening": cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel),
        "Closing": cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
    }

def show_img(title, arr, caption=None):
    st.image(arr, caption=caption or title, use_container_width=True)

def load_csv(path):
    try:
        return pd.read_csv(path) if path.exists() else None
    except Exception:
        return None

# -------------------- SIDEBAR --------------------
st.sidebar.markdown("<div style='padding:13px 12px 15px;border:1px solid rgba(155,140,255,.28);border-radius:16px;background:linear-gradient(140deg,rgba(91,77,170,.22),rgba(28,143,151,.12));'><div style='font-size:1.7rem'>🩻</div><div style='font-family:Manrope;font-weight:800;font-size:1.18rem;color:#f5f4ff'>X-RAY INTELLIGENCE</div><div style='font-size:.75rem;color:#aebbd9;margin-top:4px'>DIGITAL IMAGE PROCESSING LAB</div></div>", unsafe_allow_html=True)
st.sidebar.caption("DSC4019 • Research & Analysis")
page = st.sidebar.radio("NAVIGATION", [
    "Overview", "Dataset Explorer", "Image Preprocessing",
    "Enhancement & Filtering", "Frequency & Compression",
    "Segmentation & Edges", "Feature Extraction",
    "AI Classification", "Model Evaluation", "About Project"
])
st.sidebar.markdown("---")
st.sidebar.caption("Academic research demonstration • Not a clinical diagnostic tool")

# -------------------- HEADER --------------------
st.markdown(f"""
<div class="hero">
  <div class="hero-kicker">✦ DIGITAL HEALTH • COMPUTER VISION • MACHINE LEARNING</div>
  <h1>AI-Powered Chest X-ray<br>Image Intelligence</h1>
  <p>An integrated research workspace for image preprocessing, enhancement, frequency analysis, segmentation, feature engineering and machine-learning classification.</p>
  <div class="hero-tags"><span class="hero-tag">NORMAL vs PNEUMONIA</span><span class="hero-tag">OpenCV + scikit-image</span><span class="hero-tag">DSC4019 Project</span></div>
</div>
""", unsafe_allow_html=True)
st.markdown(f"<div class='section-kicker'>WORKSPACE / {page.upper()}</div>", unsafe_allow_html=True)

# -------------------- OVERVIEW --------------------
if page == "Overview":
    st.markdown("### Your intelligent imaging workspace")
    st.markdown("<div class='card'><div class='section-kicker'>FROM PIXELS TO INSIGHT</div><h4>One platform. Eight analytical stages.</h4><p class='small-muted'>Explore chest X-ray images through classical digital image processing, quantitative feature extraction and machine-learning classification. Choose a module from the navigation panel to begin your analysis.</p></div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training images", "5,216")
    c2.metric("Testing images", "624")
    c3.metric("Image classes", "2")
    c4.metric("Processing modules", "8+")
    st.markdown("### Platform modules")
    cards = [
        ("01", "Dataset Explorer", "Explore NORMAL and PNEUMONIA image groups."),
        ("02", "Preprocessing", "Grayscale, resize, normalize and enhance images."),
        ("03", "Filtering", "Mean, Gaussian, median and sharpening filters."),
        ("04", "Frequency Domain", "Fourier spectrum, low/high-pass filters and compression."),
        ("05", "Segmentation", "Thresholding, Canny edges and morphology."),
        ("06", "Feature Extraction", "GLCM texture, shape and intensity descriptors."),
        ("07", "AI Classification", "Predict using the saved trained feature classifier."),
        ("08", "Evaluation", "Review actual official test metrics and confusion matrix.")
    ]
    cols = st.columns(4)
    for i, (num, title, desc) in enumerate(cards):
        with cols[i % 4]:
            st.markdown(f"<div class='card'><span style='color:#7ee9dc;font-weight:800;letter-spacing:.12em'>MODULE {num}</span><h4>{title}</h4><p class='small-muted'>{desc}</p></div>", unsafe_allow_html=True)
    st.info("The classifier becomes available after the notebook has been run successfully and the model file is saved in the project's models folder.")

# -------------------- DATASET --------------------
elif page == "Dataset Explorer":
    st.markdown("### Dataset Explorer")
    st.write("Dataset: Chest X-Ray Images (Pneumonia), organized into train, test and validation folders.")
    counts = pd.DataFrame({
        "Split": ["Train", "Train", "Test", "Test", "Validation", "Validation"],
        "Class": ["NORMAL", "PNEUMONIA"] * 3,
        "Images": [1341, 3875, 234, 390, 8, 8]
    })
    st.dataframe(counts, use_container_width=True, hide_index=True)
    st.bar_chart(counts.pivot(index="Split", columns="Class", values="Images"))
    st.caption("Validation contains only 16 images; treat validation-based conclusions cautiously.")
    split = st.selectbox("Browse sample images from", ["train", "test", "val"])
    cls = st.selectbox("Image class", ["NORMAL", "PNEUMONIA"])
    folder = DATASET_DIR / split / cls
    if folder.exists():
        files = sorted([p for p in folder.iterdir() if p.suffix.lower() in [".jpeg", ".jpg", ".png"]])
        if files:
            chosen = st.selectbox("Choose an image", files, format_func=lambda p: p.name)
            st.image(str(chosen), caption=f"{split.upper()} • {cls} • {chosen.name}", width=520)
            st.caption(f"Images in this folder: {len(files)}")
        else:
            st.warning(f"No images found in {folder}")
    else:
        st.warning(f"Dataset folder not found: {folder}. Check that chest_xray is beside app.py.")

# -------------------- UPLOAD PAGE SHARED --------------------
elif page in ["Image Preprocessing", "Enhancement & Filtering", "Frequency & Compression",
              "Segmentation & Edges", "Feature Extraction", "AI Classification"]:
    st.markdown(f"### {page}")
    uploaded = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg"], key=page)
    if uploaded is None:
        st.info("Upload a chest X-ray image to activate this module.")
    else:
        rgb, gray = to_gray(uploaded)
        resized = cv2.resize(gray, IMG_SIZE)
        st.markdown("#### Uploaded image")
        a, b = st.columns(2)
        with a:
            show_img("Original image", rgb)
        with b:
            show_img("Grayscale image", gray)

        if page == "Image Preprocessing":
            normalized = resized.astype(np.float32) / 255.0
            gaussian = cv2.GaussianBlur(resized, (5, 5), 0)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
            outputs = [("Resized (224×224)", resized), ("Normalized (0–1)", normalized),
                       ("Gaussian smoothed", gaussian), ("CLAHE enhanced", clahe)]
            cols = st.columns(2)
            for i, (name, arr) in enumerate(outputs):
                with cols[i % 2]:
                    show_img(name, arr)

        elif page == "Enhancement & Filtering":
            operation = st.selectbox("Choose processing operation", [
                "Histogram equalization", "Mean filter", "Gaussian filter",
                "Median filter", "Laplacian sharpening", "Unsharp masking",
                "CLAHE enhancement"
            ])
            if operation == "Histogram equalization":
                result = cv2.equalizeHist(resized)
            elif operation == "Mean filter":
                result = cv2.blur(resized, (5, 5))
            elif operation == "Gaussian filter":
                result = cv2.GaussianBlur(resized, (5, 5), 0)
            elif operation == "Median filter":
                result = cv2.medianBlur(resized, 5)
            elif operation == "Laplacian sharpening":
                lap = cv2.Laplacian(resized, cv2.CV_64F)
                result = np.uint8(np.clip(resized.astype(np.float64) - 0.5 * lap, 0, 255))
            elif operation == "Unsharp masking":
                blur = cv2.GaussianBlur(resized, (5, 5), 0)
                result = cv2.addWeighted(resized, 1.5, blur, -0.5, 0)
            else:
                result = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
            x, y = st.columns(2)
            with x: show_img("Original resized image", resized)
            with y: show_img(operation, result)
            st.markdown("#### Intensity histogram")
            fig, ax = plt.subplots()
            ax.hist(resized.ravel(), bins=256, range=(0, 256), alpha=.55, label="Original")
            ax.hist(result.ravel(), bins=256, range=(0, 256), alpha=.55, label="Processed")
            ax.set_xlabel("Pixel intensity"); ax.set_ylabel("Frequency"); ax.legend()
            st.pyplot(fig); plt.close(fig)

        elif page == "Frequency & Compression":
            st.markdown("#### Fourier frequency analysis")
            spectrum = dft_spectrum(resized)
            radius = st.slider("Frequency filter radius", 5, 100, 30)
            mode = st.radio("Frequency filter", ["Low-pass", "High-pass"], horizontal=True)
            filtered = frequency_filter(resized, mode, radius)
            c1, c2, c3 = st.columns(3)
            with c1: show_img("Resized image", resized)
            with c2: show_img("DFT magnitude spectrum", spectrum)
            with c3: show_img(f"{mode} output", filtered)
            st.markdown("#### JPEG compression comparison")
            quality = st.slider("JPEG quality", 5, 100, 50, 5)
            ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
            decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
            mse = float(np.mean((resized.astype(float) - decoded.astype(float)) ** 2))
            psnr = float("inf") if mse == 0 else 10 * np.log10((255 ** 2) / mse)
            c1, c2, c3 = st.columns(3)
            c1.metric("JPEG quality", f"{quality}%")
            c2.metric("MSE", f"{mse:.2f}")
            c3.metric("PSNR", "∞" if np.isinf(psnr) else f"{psnr:.2f} dB")
            show_img("Compressed image", decoded)

        elif page == "Segmentation & Edges":
            outputs = segmentation_outputs(resized)
            selected = st.selectbox("Select segmentation / morphology output", list(outputs.keys()))
            c1, c2 = st.columns(2)
            with c1: show_img("Original resized image", resized)
            with c2: show_img(selected, outputs[selected])
            with st.expander("View all segmentation outputs"):
                cols = st.columns(2)
                for i, (name, arr) in enumerate(outputs.items()):
                    with cols[i % 2]: show_img(name, arr)

        elif page == "Feature Extraction":
            feature_df, feature_image = feature_row(gray)
            st.markdown("#### Extracted numerical features")
            st.dataframe(feature_df.T.rename(columns={0: "Value"}), use_container_width=True)
            st.markdown("#### Feature profile")
            st.bar_chart(feature_df.T.rename(columns={0: "Value"}))
            st.caption("Shape values are computed from the largest contour after Otsu thresholding; they are not lesion-specific measurements.")

        elif page == "AI Classification":
            st.markdown("#### Model prediction")
            if st.button("Run AI classification", type="primary"):
                if not MODEL_PATH.exists():
                    st.error(f"Trained model not found: {MODEL_PATH}")
                    st.warning("Run the notebook through the model-saving cell first. It should create models/chest_xray_feature_classifier.joblib.")
                else:
                    try:
                        bundle = joblib.load(MODEL_PATH)
                        model = bundle["model"]
                        feature_columns = bundle["feature_columns"]
                        features, _ = feature_row(gray)
                        features = features.reindex(columns=feature_columns, fill_value=0)
                        prediction = int(model.predict(features)[0])
                        label = "PNEUMONIA" if prediction == 1 else "NORMAL"
                        st.session_state["last_prediction"] = label
                        st.session_state["last_confidence"] = None
                        if hasattr(model, "predict_proba"):
                            probs = model.predict_proba(features)[0]
                            class_order = list(model.classes_)
                            positive_idx = class_order.index(prediction)
                            st.session_state["last_confidence"] = float(probs[positive_idx])
                        st.session_state["last_model_name"] = bundle.get("selected_model", "Saved classifier")
                    except Exception as exc:
                        st.error(f"Could not run the saved model: {exc}")
            if "last_prediction" in st.session_state:
                label = st.session_state["last_prediction"]
                st.success(f"Model output: {label}")
                conf = st.session_state.get("last_confidence")
                if conf is not None:
                    st.metric("Model probability for predicted class", f"{conf * 100:.1f}%")
                st.caption(f"Model: {st.session_state.get('last_model_name', 'Saved classifier')}")
                st.warning("This is an academic machine-learning demonstration, not a medical diagnosis. Do not use it for clinical decisions.")

# -------------------- EVALUATION --------------------
elif page == "Model Evaluation":
    st.markdown("### Official test-set model evaluation")
    metrics = load_csv(RESULT_DIR / "official_test_metrics.csv")
    comparison = load_csv(RESULT_DIR / "model_comparison_validation.csv")
    if metrics is not None:
        row = metrics.iloc[0]
        cols = st.columns(4)
        metric_keys = [("Accuracy", "Accuracy"), ("Precision", "Precision (PNEUMONIA)"),
                       ("Recall", "Recall (PNEUMONIA)"), ("F1-score", "F1-Score (PNEUMONIA)")]
        for col, (label, key) in zip(cols, metric_keys):
            if key in metrics.columns:
                col.metric(label, f"{float(row[key]) * 100:.2f}%")
        st.write("Selected model:", row.get("Selected Model", "Not specified"))
        st.dataframe(metrics, use_container_width=True)
    else:
        st.info("Evaluation metrics will appear here after the notebook creates outputs/results/official_test_metrics.csv.")
    if comparison is not None:
        st.markdown("#### Validation model comparison")
        st.dataframe(comparison, use_container_width=True)
        if "Model" in comparison.columns and "Macro F1" in comparison.columns:
            st.bar_chart(comparison.set_index("Model")[["Macro F1", "Accuracy", "Precision", "Recall"]])
    cm_path = GRAPH_DIR / "official_test_confusion_matrix.png"
    if cm_path.exists():
        st.markdown("#### Confusion matrix")
        st.image(str(cm_path), use_container_width=False)
    pred_path = RESULT_DIR / "official_test_predictions.csv"
    preds = load_csv(pred_path)
    if preds is not None:
        with st.expander("Official test predictions"):
            st.dataframe(preds.head(100), use_container_width=True)

# -------------------- ABOUT --------------------
elif page == "About Project":
    st.markdown("### Project overview")
    st.markdown("""
    <div class='card'>
    <h4>Objective</h4>
    Develop an integrated image-processing and analysis platform that demonstrates preprocessing,
    enhancement, spatial and frequency filtering, segmentation, feature extraction and machine-learning
    classification on chest X-ray images.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("**Dataset:** Chest X-Ray Images (Pneumonia), with NORMAL and PNEUMONIA categories.")
    st.markdown("**Technologies:** Python, OpenCV, NumPy, Pandas, Matplotlib, scikit-image, scikit-learn, Streamlit.")
    st.markdown("**Workflow:** Image upload → preprocessing → enhancement/filtering → segmentation → feature extraction → classification → evaluation.")
    st.warning("Research prototype only. It is not validated for medical use and must not be used to diagnose or treat patients.")

st.markdown("---")
st.markdown("<div style='display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#9eabc9;font-size:.8rem'><span>🩻 X-RAY INTELLIGENCE · DSC4019</span><span>Academic demonstration only · Not a clinical diagnostic tool</span></div>", unsafe_allow_html=True)
