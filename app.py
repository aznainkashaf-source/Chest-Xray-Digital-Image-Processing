
from pathlib import Path
import joblib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# ------------------------------------------------------------
# X-RAY INTELLIGENCE | DSC4019 DIGITAL IMAGE PROCESSING
# ------------------------------------------------------------

st.set_page_config(
    page_title="X-Ray Intelligence | Medical Imaging Lab",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
GRAPHS = ROOT / "outputs" / "graphs"
RESULTS = ROOT / "outputs" / "results"

MODEL_CANDIDATES = [
    ROOT / "models" / "chest_xray_feature_classifier.joblib",
    ROOT / "models" / "chest_xray_classification_model.pkl",
    ROOT / "models" / "chest_xray_feature_classifier.pkl",
]

MODEL = next(
    (p for p in MODEL_CANDIDATES if p.exists()),
    MODEL_CANDIDATES[0]
)

PAGES = [
    "Overview",
    "Image Processing",
    "Enhancement",
    "Frequency Lab",
    "Segmentation",
    "Feature Studio",
    "AI Classification",
    "Model Evaluation",
    "Dataset Explorer"
]

# ------------------------------------------------------------
# PAGE INFORMATION
# ------------------------------------------------------------

PAGE_INFO = {
    "Overview": (
        "MEDICAL IMAGING PLATFORM",
        "A clearer view of every pixel.",
        "A complete digital image processing journey — from the original chest radiograph to image analysis and machine-learning output.",
        "linear-gradient(120deg,#101b3d 0%,#3156a6 55%,#47c6c7 100%)",
        "https://images.unsplash.com/photo-1584982751601-97dcc096659c?w=1500"
    ),

    "Image Processing": (
        "IMAGE PREPARATION",
        "Prepare the image. Reveal the detail.",
        "Explore grayscale conversion, resizing, normalization, denoising and contrast-limited enhancement.",
        "linear-gradient(120deg,#102b46,#167d91,#45c6b5)",
        "https://images.unsplash.com/photo-1511174511562-5f7f18b874f8?w=1500"
    ),

    "Enhancement": (
        "IMAGE ENHANCEMENT",
        "Bring hidden structures into focus.",
        "Compare smoothing, histogram equalization and sharpening techniques on a chest X-ray.",
        "linear-gradient(120deg,#35205f,#8a4fa8,#ee8ca7)",
        "https://images.unsplash.com/photo-1579684385127-1ef15d508118?w=1500"
    ),

    "Frequency Lab": (
        "FREQUENCY DOMAIN",
        "See beyond the visible image.",
        "Inspect the Fourier spectrum and experiment with low-pass and high-pass filtering.",
        "linear-gradient(120deg,#142c48,#386c9b,#8ad1d1)",
        "https://images.unsplash.com/photo-1559757175-0eb30cd8c063?w=1500"
    ),

    "Segmentation": (
        "IMAGE SEGMENTATION",
        "Separate signal from background.",
        "Explore thresholding, edge detection, contours and morphological operations.",
        "linear-gradient(120deg,#42204f,#a34d85,#f2a6a1)",
        "https://images.unsplash.com/photo-1530497610245-94d3c16cda28?w=1500"
    ),

    "Feature Studio": (
        "FEATURE EXTRACTION",
        "Turn image patterns into measurable data.",
        "Extract intensity, GLCM texture, shape and edge descriptors from an uploaded image.",
        "linear-gradient(120deg,#123d3b,#258c83,#b1d879)",
        "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=1500"
    ),

    "AI Classification": (
        "MACHINE LEARNING",
        "A model-assisted view of the X-ray.",
        "Use the saved project classifier to produce an educational NORMAL or PNEUMONIA class output.",
        "linear-gradient(120deg,#1e2455,#6254b5,#b2a6f5)",
        "https://images.unsplash.com/photo-1584515933487-779824d29309?w=1500"
    ),

    "Model Evaluation": (
        "MODEL PERFORMANCE",
        "Measure. Compare. Understand.",
        "Review validation comparisons, final test metrics and saved evaluation plots.",
        "linear-gradient(120deg,#18364a,#287d9a,#80c9d2)",
        "https://images.unsplash.com/photo-1576091160550-2173dba999ef?w=1500"
    ),

    "Dataset Explorer": (
        "DATASET INTELLIGENCE",
        "Understand the data behind the model.",
        "Inspect dataset-level features, class distributions and project summary outputs.",
        "linear-gradient(120deg,#3c2945,#8a5c78,#e5b3a6)",
        "https://images.unsplash.com/photo-1579154204601-01588f351e67?w=1500"
    )
}


# ------------------------------------------------------------
# COMPLETE WEBSITE DESIGN
# ------------------------------------------------------------

def apply_style(page):

    info = PAGE_INFO[page]

    accent = {
        "Overview": "#47c6c7",
        "Image Processing": "#45c6b5",
        "Enhancement": "#ee8ca7",
        "Frequency Lab": "#8ad1d1",
        "Segmentation": "#f2a6a1",
        "Feature Studio": "#b1d879",
        "AI Classification": "#b2a6f5",
        "Model Evaluation": "#80c9d2",
        "Dataset Explorer": "#e5b3a6"
    }[page]

    st.markdown(f"""
    <style>

    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    /* ==========================================
       GLOBAL TYPOGRAPHY
       ========================================== */

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}

    /* ==========================================
       METALLIC SILVER MAIN BACKGROUND
       ========================================== */

    .stApp {{
        background:
            radial-gradient(
                ellipse at 12% 8%,
                rgba(255,255,255,0.98),
                transparent 42%
            ),
            radial-gradient(
                ellipse at 88% 90%,
                rgba(198,211,218,0.55),
                transparent 45%
            ),
            linear-gradient(
                135deg,
                #edf1f3 0%,
                #dce3e7 35%,
                #f7f8f8 68%,
                #e0e6e9 100%
            );
    }}

    .block-container {{
        max-width: 1500px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }}

    /* ==========================================
       LIGHT SAGE GREEN SIDEBAR
       ========================================== */

    [data-testid="stSidebar"] {{
        background: #DCE8DC !important;
    }}

    [data-testid="stSidebar"] > div:first-child {{
        background: linear-gradient(
            160deg,
            #E8F0E6,
            #DCE8DC,
            #D1E0D2
        ) !important;
    }}

    [data-testid="stSidebar"] * {{
        color: #244333 !important;
    }}

    [data-testid="stSidebar"] .brand {{
        color: #244333 !important;
        font-weight: 800;
    }}

    [data-testid="stSidebar"] .brand-sub {{
        color: #526B5B !important;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        padding: 9px 11px;
        border-radius: 10px;
        transition: background 0.2s ease;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background: #C7D9C8;
    }}

    [data-testid="stSidebar"] [data-testid="stFileUploader"] {{
        background: #F3F7F1 !important;
        border: 1px solid #B9CCBA;
        border-radius: 12px;
        padding: 10px;
    }}

    /* ==========================================
       SIDEBAR BRANDING
       ========================================== */

    .brand {{
        font-family: Manrope, sans-serif;
        font-size: 23px;
        font-weight: 800;
        letter-spacing: -.7px;
        color: #244333;
        margin: 3px 0 0;
    }}

    .brand-sub {{
        font-size: 10px;
        letter-spacing: 2.2px;
        color: #526B5B;
        text-transform: uppercase;
        margin: 2px 0 20px;
    }}

    /* ==========================================
       HERO BANNER
       ========================================== */

    .topline {{
        font-size: 10px;
        letter-spacing: 2.7px;
        font-weight: 700;
        color: {accent};
        margin: 0 0 9px;
    }}

    .hero {{
        background: {info[3]};
        border-radius: 25px;
        padding: 35px 38px;
        color: white;
        min-height: 230px;
        box-shadow: 0 18px 45px rgba(25,42,75,.16);
        position: relative;
        overflow: hidden;
        margin: 5px 0 23px;
    }}

    .hero:after {{
        content: "";
        position: absolute;
        width: 310px;
        height: 310px;
        border: 1px solid rgba(255,255,255,.22);
        border-radius: 50%;
        right: -65px;
        top: -115px;
        box-shadow:
            0 0 0 35px rgba(255,255,255,.06),
            0 0 0 75px rgba(255,255,255,.04);
    }}

    .hero h1 {{
        font-family: Manrope, sans-serif;
        font-size: clamp(29px,4vw,46px);
        line-height: 1.08;
        letter-spacing: -1.7px;
        margin: 0 0 12px;
        max-width: 760px;
        color: #fff;
    }}

    .hero p {{
        font-size: 15px;
        line-height: 1.6;
        max-width: 700px;
        color: rgba(255,255,255,.9);
        margin: 0;
    }}

    .hero-tag {{
        display: inline-block;
        border: 1px solid rgba(255,255,255,.4);
        border-radius: 30px;
        padding: 6px 11px;
        font-size: 9px;
        letter-spacing: 2px;
        font-weight: 700;
        margin-bottom: 15px;
    }}

    /* ==========================================
       METALLIC GLASS CARDS
       ========================================== */

    .glass-card {{
        background: linear-gradient(
            145deg,
            #ffffff 0%,
            #f3f6f7 48%,
            #e6ecef 100%
        );
        border: 1px solid #d4dde1;
        border-radius: 19px;
        padding: 19px 20px;
        box-shadow:
            0 9px 25px rgba(35,52,83,.075),
            inset 0 1px 1px rgba(255,255,255,.95);
        min-height: 112px;
    }}

    .glass-card .kicker {{
        font-size: 10px;
        letter-spacing: 1.3px;
        color: #738199;
        text-transform: uppercase;
        font-weight: 700;
    }}

    .glass-card .value {{
        font-family: Manrope, sans-serif;
        font-size: 25px;
        font-weight: 800;
        color: #1b2945;
        margin-top: 8px;
    }}

    /* ==========================================
       SECTION HEADINGS
       ========================================== */

    .section-title {{
        font-family: Manrope, sans-serif;
        font-size: 22px;
        font-weight: 800;
        color: #1c2944;
        margin: 22px 0 5px;
    }}

    .section-note {{
        color: #687789;
        font-size: 13px;
        margin-bottom: 14px;
    }}

    /* ==========================================
       METALLIC WORKFLOW CARDS
       ========================================== */

    .step-card {{
        background: linear-gradient(
            145deg,
            #ffffff 0%,
            #f0f4f5 55%,
            #e4eaed 100%
        );
        border: 1px solid #d5dfe3;
        border-radius: 16px;
        padding: 17px;
        height: 100%;
        box-shadow:
            0 7px 20px rgba(34,52,84,.07),
            inset 0 1px 1px rgba(255,255,255,.95);
    }}

    .step-no {{
        color: {accent};
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.5px;
    }}

    .step-title {{
        font-family: Manrope, sans-serif;
        font-weight: 800;
        color: #24314c;
        font-size: 15px;
        margin: 7px 0;
    }}

    .step-desc {{
        font-size: 12px;
        line-height: 1.5;
        color: #687789;
    }}

    /* ==========================================
       NOTICE AND METRICS
       ========================================== */

    .notice {{
        background: #fff9e9;
        border: 1px solid #f1dfae;
        border-left: 5px solid #d8a83d;
        border-radius: 12px;
        padding: 13px 16px;
        color: #705722;
        font-size: 12px;
    }}

    div[data-testid="stMetric"] {{
        background: linear-gradient(145deg,#ffffff,#edf2f4);
        border: 1px solid #d5dfe3;
        border-radius: 15px;
        padding: 13px;
        box-shadow: 0 5px 16px rgba(35,52,83,.06);
    }}

    /* ==========================================
       BUTTONS
       ========================================== */

    .stButton>button {{
        border-radius: 12px;
        border: 0;
        background: {info[3]};
        color: white;
        font-weight: 700;
        padding: .65rem 1rem;
        transition: transform .2s ease, box-shadow .2s ease;
    }}

    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 7px 18px rgba(35,52,83,.18);
    }}

    .stDownloadButton>button {{
        border-radius: 12px;
    }}

    /* ==========================================
       HEADINGS AND DATA TABLES
       ========================================== */

    h2, h3 {{
        font-family: Manrope, sans-serif;
        color: #1c2944;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid #d5dfe3;
        border-radius: 12px;
        overflow: hidden;
    }}

    </style>
    """, unsafe_allow_html=True)


# ------------------------------------------------------------
# REUSABLE FUNCTIONS
# ------------------------------------------------------------

def metric(label, value):
    st.markdown(
        f'<div class="glass-card">'
        f'<div class="kicker">{label}</div>'
        f'<div class="value">{value}</div>'
        f'</div>',
        unsafe_allow_html=True
    )


def picture(image, title, cmap="gray"):
    fig, ax = plt.subplots(figsize=(5, 3.7))
    ax.imshow(image, cmap=cmap)
    ax.set_title(title, fontsize=11, pad=10)
    ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def features(image):

    image = cv2.resize(
        image,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    result = {
        "Mean Intensity": float(np.mean(image)),
        "Std Intensity": float(np.std(image)),
        "Min Intensity": float(np.min(image)),
        "Max Intensity": float(np.max(image)),
        "Median Intensity": float(np.median(image))
    }

    quantized = (image // 16).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=16,
        symmetric=True,
        normed=True
    )

    result.update({
        "GLCM Contrast": float(graycoprops(glcm, "contrast").mean()),
        "GLCM Homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
        "GLCM Energy": float(graycoprops(glcm, "energy").mean()),
        "GLCM Correlation": float(
            np.nan_to_num(
                graycoprops(glcm, "correlation").mean(),
                nan=0.0
            )
        )
    })

    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        contour = max(contours, key=cv2.contourArea)

        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))

        x, y, w, h = cv2.boundingRect(contour)

        aspect = float(w / h) if h else 0.0

        circularity = (
            float(4 * np.pi * area / perimeter**2)
            if perimeter else 0.0
        )

    else:
        area = perimeter = aspect = circularity = 0.0

    result.update({
        "Contour Area": area,
        "Contour Perimeter": perimeter,
        "Aspect Ratio": aspect,
        "Circularity": circularity,
        "Edge Density": float(
            np.count_nonzero(cv2.Canny(image, 50, 150)) / image.size
        )
    })

    return result


def csv_result(name):
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def saved_graph(name, caption):
    path = GRAPHS / name

    if path.exists():
        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )
        return True

    return False


def section_heading(title, note=None):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )

    if note:
        st.markdown(
            f'<div class="section-note">{note}</div>',
            unsafe_allow_html=True
        )


# ------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="brand">✚ X-RAY INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-sub">Digital Imaging Laboratory</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Explore the platform")

    page = st.radio(
        "NAVIGATION",
        PAGES,
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("**PROJECT**")

    st.caption("DSC4019 · Digital Image Processing")
    st.caption("CHEST X-RAY · NORMAL / PNEUMONIA")

    st.markdown("---")

    st.caption("Upload an image on an analysis page to begin.")

    uploaded = st.file_uploader(
        "Choose chest X-ray",
        type=["png", "jpg", "jpeg"]
    )

    st.markdown("---")

    st.caption(
        "Academic prototype · Not for clinical diagnosis"
    )


# ------------------------------------------------------------
# PAGE HEADER
# ------------------------------------------------------------

apply_style(page)

eyebrow, headline, description, gradient, banner_image = PAGE_INFO[page]

st.markdown(
    f'<div class="hero">'
    f'<div class="hero-tag">{eyebrow}</div>'
    f'<h1>{headline}</h1>'
    f'<p>{description}</p>'
    f'</div>',
    unsafe_allow_html=True
)

img = (
    np.array(Image.open(uploaded).convert("L"), dtype=np.uint8)
    if uploaded else None
)


# ------------------------------------------------------------
# OVERVIEW
# ------------------------------------------------------------

if page == "Overview":

    section_heading(
        "Your medical imaging workspace",
        "A connected workflow for image processing, feature engineering and machine-learning analysis."
    )

    summary = csv_result("project_summary.csv")

    if summary is not None and {"Item", "Result"}.issubset(summary.columns):

        values = dict(zip(summary["Item"], summary["Result"]))

        cards = [
            ("Images indexed", values.get("Total images indexed", "—")),
            ("Feature rows", values.get("Images with extracted features", "—")),
            ("Selected classifier", values.get("Selected classifier", "—")),
            ("Test accuracy", values.get("Test accuracy", "—"))
        ]

    else:

        cards = [
            ("Project", "DSC4019"),
            ("Image classes", "02"),
            ("DIP stages", "08"),
            ("ML approach", "Classical ML")
        ]

    cols = st.columns(4)

    for col, (label, value) in zip(cols, cards):
        with col:
            metric(label, value)

    section_heading(
        "The analysis pathway",
        "Choose any module from the navigation panel. Each workspace has its own visual identity."
    )

    stages = [
        ("01", "Dataset explorer", "Inspect image classes, splits and extracted dataset features."),
        ("02", "Image processing", "Prepare grayscale images, resize, normalize and denoise."),
        ("03", "Enhancement", "Improve contrast and compare smoothing and sharpening filters."),
        ("04", "Frequency lab", "Explore Fourier transform and frequency-domain filters."),
        ("05", "Segmentation", "Apply thresholding, edges, contours and morphology."),
        ("06", "Feature studio", "Measure intensity, texture, shape and edge information."),
        ("07", "AI classification", "Run the saved classifier on an uploaded chest X-ray."),
        ("08", "Model evaluation", "Review model comparisons and saved evaluation outputs.")
    ]

    for start in range(0, len(stages), 4):

        cols = st.columns(4)

        for col, (number, title, desc) in zip(
            cols,
            stages[start:start+4]
        ):

            with col:

                st.markdown(
                    f'<div class="step-card">'
                    f'<div class="step-no">STAGE {number}</div>'
                    f'<div class="step-title">{title}</div>'
                    f'<div class="step-desc">{desc}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    st.markdown("")

    st.markdown(
        '<div class="notice">'
        '<b>Responsible-use note:</b> This is an academic image-processing '
        'and machine-learning demonstration. It is not clinically validated '
        'and must not be used for diagnosis or medical decisions.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("")

    st.image(
        banner_image,
        caption="Medical imaging environment",
        use_container_width=True
    )


# ------------------------------------------------------------
# IMAGE PROCESSING
# ------------------------------------------------------------

elif page == "Image Processing":

    section_heading(
        "Pre-processing workspace",
        "Upload an X-ray from the sidebar to compare the original image with prepared versions."
    )

    if img is None:

        st.info(
            "Choose a chest X-ray using the upload control in the sidebar."
        )

    else:

        resized = cv2.resize(
            img,
            (224, 224),
            interpolation=cv2.INTER_AREA
        )

        normalized = resized.astype(np.float32) / 255.0

        denoised = cv2.GaussianBlur(
            resized,
            (5, 5),
            0
        )

        enhanced = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        ).apply(denoised)

        cols = st.columns(3)

        for col, arr, title in zip(
            cols,
            [img, resized, enhanced],
            ["Original grayscale", "Resized · 224 × 224", "Denoised + CLAHE"]
        ):

            with col:
                picture(arr, title)

        cols = st.columns(3)

        for col, (label, value) in zip(
            cols,
            [
                ("Image width", f"{img.shape[1]} px"),
                ("Image height", f"{img.shape[0]} px"),
                ("Normalized range", f"{normalized.min():.2f} – {normalized.max():.2f}")
            ]
        ):

            with col:
                metric(label, value)


# ------------------------------------------------------------
# ENHANCEMENT
# ------------------------------------------------------------

elif page == "Enhancement":

    section_heading(
        "Contrast and filtering bench",
        "Compare the effect of different spatial-domain operations."
    )

    if img is None:

        st.info(
            "Choose a chest X-ray using the upload control in the sidebar."
        )

    else:

        a = cv2.resize(img, (224, 224))

        equalized = cv2.equalizeHist(a)

        c1, c2 = st.columns(2)

        with c1:
            picture(a, "Original")

        with c2:
            picture(equalized, "Histogram equalization")

        fig, ax = plt.subplots(figsize=(9, 2.8))

        ax.hist(
            a.ravel(),
            256,
            (0, 256),
            alpha=.55,
            label="Original"
        )

        ax.hist(
            equalized.ravel(),
            256,
            (0, 256),
            alpha=.55,
            label="Equalized"
        )

        ax.set_xlabel("Pixel intensity")
        ax.set_ylabel("Frequency")
        ax.legend()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        section_heading("Smoothing filters")

        filtered = [
            a,
            cv2.blur(a, (5, 5)),
            cv2.GaussianBlur(a, (5, 5), 0),
            cv2.medianBlur(a, 5)
        ]

        cols = st.columns(4)

        for col, arr, title in zip(
            cols,
            filtered,
            ["Original", "Mean filter", "Gaussian filter", "Median filter"]
        ):

            with col:
                picture(arr, title)

        laplacian = cv2.Laplacian(a, cv2.CV_64F)

        sharpened = np.clip(
            a.astype(float) - .5 * laplacian,
            0,
            255
        ).astype(np.uint8)

        unsharp = cv2.addWeighted(
            a,
            1.5,
            cv2.GaussianBlur(a, (5, 5), 1),
            -.5,
            0
        )

        cols = st.columns(3)

        for col, arr, title in zip(
            cols,
            [a, sharpened, unsharp],
            ["Original", "Laplacian sharpening", "Unsharp masking"]
        ):

            with col:
                picture(arr, title)


# ------------------------------------------------------------
# FREQUENCY LAB
# ------------------------------------------------------------

elif page == "Frequency Lab":

    section_heading(
        "Fourier transform explorer",
        "Adjust the filter radius and observe how spatial frequencies are retained or removed."
    )

    if img is None:

        st.info(
            "Choose a chest X-ray using the upload control in the sidebar."
        )

    else:

        a = cv2.resize(img, (224, 224))

        dft = cv2.dft(
            np.float32(a),
            flags=cv2.DFT_COMPLEX_OUTPUT
        )

        shifted = np.fft.fftshift(dft)

        magnitude = cv2.magnitude(
            shifted[:, :, 0],
            shifted[:, :, 1]
        )

        spectrum = 20 * np.log(magnitude + 1)

        rows, cols = a.shape

        cy, cx = rows // 2, cols // 2

        radius = st.slider(
            "Frequency filter radius",
            5,
            100,
            30
        )

        low_mask = np.zeros(
            (rows, cols),
            np.float32
        )

        cv2.circle(
            low_mask,
            (cx, cy),
            radius,
            1,
            -1
        )

        def inverse(mask):

            shifted_back = np.fft.ifftshift(
                shifted * mask[:, :, None]
            )

            restored = cv2.idft(
                shifted_back,
                flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
            )

            return np.clip(
                restored,
                0,
                255
            ).astype(np.uint8)

        low = inverse(low_mask)
        high = inverse(1 - low_mask)

        cols = st.columns(2)

        with cols[0]:

            picture(a, "Original X-ray")
            picture(low, "Low-pass result")

        with cols[1]:

            picture(spectrum, "Fourier magnitude spectrum")
            picture(high, "High-pass result")

        section_heading("JPEG compression experiment")

        quality = st.slider(
            "JPEG quality",
            10,
            100,
            70
        )

        ok, encoded = cv2.imencode(
            ".jpg",
            a,
            [cv2.IMWRITE_JPEG_QUALITY, quality]
        )

        if ok:

            decoded = cv2.imdecode(
                encoded,
                cv2.IMREAD_GRAYSCALE
            )

            mse = float(
                np.mean(
                    (a.astype(float) - decoded.astype(float)) ** 2
                )
            )

            psnr = (
                float("inf")
                if mse == 0
                else 10 * np.log10(255 ** 2 / mse)
            )

            ratio = a.nbytes / len(encoded)

            picture(
                decoded,
                f"Compressed image · quality {quality}"
            )

            cols = st.columns(3)

            with cols[0]:
                metric("MSE", f"{mse:.3f}")

            with cols[1]:
                metric(
                    "PSNR",
                    "∞" if np.isinf(psnr) else f"{psnr:.2f} dB"
                )

            with cols[2]:
                metric(
                    "Compression ratio",
                    f"{ratio:.2f}:1"
                )


# ------------------------------------------------------------
# SEGMENTATION
# ------------------------------------------------------------

elif page == "Segmentation":

    section_heading(
        "Segmentation workbench",
        "Threshold, detect boundaries and inspect morphological transformations."
    )

    if img is None:

        st.info(
            "Choose a chest X-ray using the upload control in the sidebar."
        )

    else:

        a = cv2.resize(img, (224, 224))

        threshold, otsu = cv2.threshold(
            a,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        adaptive = cv2.adaptiveThreshold(
            a,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            5
        )

        edges = cv2.Canny(a, 50, 150)

        st.caption(
            f"Otsu threshold value: {threshold:.0f}"
        )

        cols = st.columns(3)

        for col, arr, title in zip(
            cols,
            [a, otsu, adaptive],
            ["Original", "Otsu threshold", "Adaptive threshold"]
        ):

            with col:
                picture(arr, title)

        picture(edges, "Canny edge detection")

        kernel_size = st.select_slider(
            "Morphological kernel size",
            [3, 5, 7, 9],
            value=3
        )

        kernel = np.ones(
            (kernel_size, kernel_size),
            np.uint8
        )

        operations = [
            otsu,
            cv2.erode(otsu, kernel),
            cv2.dilate(otsu, kernel),
            cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel),
            cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
        ]

        cols = st.columns(5)

        for col, arr, title in zip(
            cols,
            operations,
            ["Binary", "Erosion", "Dilation", "Opening", "Closing"]
        ):

            with col:
                picture(arr, title)

        contours, _ = cv2.findContours(
            otsu.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        colour = cv2.cvtColor(
            a,
            cv2.COLOR_GRAY2BGR
        )

        cv2.drawContours(
            colour,
            contours,
            -1,
            (0, 255, 0),
            1
        )

        st.caption(
            f"External contours detected: {len(contours)}"
        )

        picture(
            cv2.cvtColor(colour, cv2.COLOR_BGR2RGB),
            "Contour detection",
            cmap=None
        )


# ------------------------------------------------------------
# FEATURE STUDIO
# ------------------------------------------------------------

elif page == "Feature Studio":

    section_heading(
        "Feature extraction studio",
        "Convert image properties into a structured feature table and downloadable CSV."
    )

    if img is None:

        st.info(
            "Choose a chest X-ray using the upload control in the sidebar."
        )

    else:

        extracted = features(img)

        frame = pd.DataFrame({
            "Feature": list(extracted),
            "Value": list(extracted.values())
        })

        c1, c2 = st.columns([1, 1.2])

        with c1:
            picture(
                cv2.resize(img, (128, 128)),
                "Image used for feature extraction"
            )

        with c2:
            st.dataframe(
                frame,
                use_container_width=True,
                hide_index=True
            )

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.bar(
            frame["Feature"],
            frame["Value"]
        )

        ax.set_ylabel("Feature value")
        ax.tick_params(axis="x", rotation=65)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.download_button(
            "Download extracted features · CSV",
            frame.to_csv(index=False).encode(),
            "uploaded_xray_features.csv",
            "text/csv"
        )


# ------------------------------------------------------------
# AI CLASSIFICATION
# ------------------------------------------------------------

elif page == "AI Classification":

    section_heading(
        "Saved machine-learning classifier",
        "Upload a chest X-ray and run the model trained for this project."
    )

    if img is None:

        st.info(
            "Choose a chest X-ray using the upload control in the sidebar."
        )

    else:

        picture(img, "Uploaded chest X-ray")

        if not MODEL.exists():

            st.error(
                f"Saved model not found. Expected one of: "
                f"{', '.join(str(p.relative_to(ROOT)) for p in MODEL_CANDIDATES)}"
            )

            st.info(
                "Place the model generated by your notebook inside the repository's models folder."
            )

        elif st.button(
            "Analyse X-ray",
            type="primary",
            use_container_width=True
        ):

            try:

                bundle = joblib.load(MODEL)

                feature_row = pd.DataFrame([
                    features(img)
                ])

                columns = bundle.get(
                    "feature_columns",
                    list(feature_row.columns)
                )

                feature_row = feature_row[columns]

                classifier = bundle.get(
                    "model",
                    bundle.get("classifier")
                )

                if classifier is None:
                    raise ValueError(
                        "The saved model bundle does not contain a 'model' or 'classifier' object."
                    )

                prediction = int(
                    classifier.predict(feature_row)[0]
                )

                label_map = bundle.get(
                    "label_map",
                    {0: "NORMAL", 1: "PNEUMONIA"}
                )

                if isinstance(label_map, dict):

                    name = label_map.get(
                        prediction,
                        label_map.get(str(prediction), str(prediction))
                    )

                else:

                    name = str(prediction)

                st.markdown("### Classification output")

                if str(name).upper() == "PNEUMONIA":

                    st.warning(
                        "Model output: PNEUMONIA class"
                    )

                else:

                    st.success(
                        f"Model output: {name}"
                    )

                c1, c2 = st.columns(2)

                with c1:
                    metric("Predicted class", name)

                with c2:
                    metric(
                        "Selected model",
                        bundle.get(
                            "selected_model",
                            type(classifier).__name__
                        )
                    )

                if hasattr(classifier, "predict_proba"):

                    probabilities = classifier.predict_proba(
                        feature_row
                    )[0]

                    classes = getattr(
                        classifier,
                        "classes_",
                        range(len(probabilities))
                    )

                    labels = []

                    for value in classes:

                        labels.append(
                            label_map.get(int(value), str(value))
                            if isinstance(label_map, dict)
                            else str(value)
                        )

                    probability_frame = pd.DataFrame({
                        "Class": labels,
                        "Model score": probabilities
                    }).set_index("Class")

                    st.bar_chart(probability_frame)

                    st.dataframe(
                        probability_frame.reset_index(),
                        use_container_width=True,
                        hide_index=True
                    )

                st.caption(
                    "Model scores are not clinical probabilities or a medical diagnosis."
                )

            except Exception as error:

                st.error(
                    f"Classification failed: {error}"
                )


# ------------------------------------------------------------
# MODEL EVALUATION
# ------------------------------------------------------------

elif page == "Model Evaluation":

    section_heading(
        "Evaluation centre",
        "View saved validation comparisons, final test metrics and model performance plots."
    )

    comparison = csv_result(
        "validation_model_comparison.csv"
    )

    final_metrics = csv_result(
        "final_test_metrics.csv"
    )

    if comparison is not None:

        st.markdown("#### Validation model comparison")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        metric_columns = [
            c for c in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "Balanced Accuracy",
                "ROC-AUC"
            ]
            if c in comparison.columns
        ]

        if metric_columns and "Model" in comparison.columns:

            st.bar_chart(
                comparison.set_index("Model")[metric_columns]
            )

    else:

        st.info(
            "Validation comparison will appear when the notebook output file is available."
        )

    if final_metrics is not None:

        st.markdown("#### Final test-set metrics")

        st.dataframe(
            final_metrics,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Final test metrics will appear when the notebook evaluation output is available."
        )

    st.markdown("#### Evaluation plots")

    found = False

    for filename, title in [
        ("test_confusion_matrix.png", "Confusion matrix"),
        ("test_roc_curve.png", "ROC curve"),
        ("feature_selection_scores.png", "Feature selection scores"),
        ("official_test_confusion_matrix.png", "Official test confusion matrix")
    ]:

        found = saved_graph(filename, title) or found

    if not found:

        st.info(
            "No saved evaluation plots found in outputs/graphs yet."
        )


# ------------------------------------------------------------
# DATASET EXPLORER
# ------------------------------------------------------------

elif page == "Dataset Explorer":

    section_heading(
        "Dataset explorer",
        "Explore the generated feature table and project summary files."
    )

    data = csv_result(
        "chest_xray_dataset_features.csv"
    )

    summary = csv_result(
        "project_summary.csv"
    )

    if data is not None:

        st.markdown("#### Extracted dataset features")

        st.dataframe(
            data.head(100),
            use_container_width=True
        )

        if {"Dataset", "Class"}.issubset(data.columns):

            distribution = pd.crosstab(
                data["Dataset"],
                data["Class"]
            )

            st.markdown(
                "#### Image distribution by split and class"
            )

            c1, c2 = st.columns([1, 1.3])

            with c1:

                st.dataframe(
                    distribution,
                    use_container_width=True
                )

            with c2:

                st.bar_chart(distribution)

        st.download_button(
            "Download dataset features · CSV",
            data.to_csv(index=False).encode(),
            "chest_xray_dataset_features.csv",
            "text/csv"
        )

    else:

        st.info(
            "Run the dataset feature-export cell in your notebook to create outputs/results/chest_xray_dataset_features.csv."
        )

    if summary is not None:

        st.markdown("#### Project summary")

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.markdown("---")

st.caption(
    "X-Ray Intelligence · DSC4019 Digital Image Processing · "
    "Educational prototype only — not a clinical diagnostic system."
)
