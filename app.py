from pathlib import Path
import joblib, cv2, numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

st.set_page_config(page_title="Chest X-ray Image Analysis", page_icon="🩻", layout="wide")
ROOT = Path(__file__).resolve().parent
GRAPHS, RESULTS = ROOT/"outputs"/"graphs", ROOT/"outputs"/"results"
MODEL = ROOT/"models"/"chest_xray_classification_model.pkl"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f4f7fb}.block-container{max-width:1450px;padding-top:1.5rem}
.hero{background:linear-gradient(115deg,#102a43,#176b87,#20a39e);padding:28px 32px;border-radius:18px;color:white;margin-bottom:22px}
.hero h1{font-family:Manrope,sans-serif;font-size:30px;margin:0 0 8px}
.hero p{margin:0;opacity:.9}
.metric{background:white;border:1px solid #e7edf3;border-radius:14px;padding:17px;min-height:95px}
.metric small{color:#66788a;font-weight:600}.metric strong{display:block;color:#102a43;font-size:24px;margin-top:7px}
div[data-testid="stSidebar"]{background:#102a43}div[data-testid="stSidebar"] *{color:#f3f7fa}
.notice{background:#fff8e6;border-left:4px solid #e0a526;padding:12px 15px;border-radius:8px;color:#624b16}
</style>
""", unsafe_allow_html=True)

def metric(label, value):
    st.markdown(f'<div class="metric"><small>{label}</small><strong>{value}</strong></div>', unsafe_allow_html=True)

def picture(img, title, cmap="gray"):
    fig, ax = plt.subplots(figsize=(5,4))
    ax.imshow(img, cmap=cmap); ax.set_title(title); ax.axis("off"); fig.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close(fig)

def features(image):
    image = cv2.resize(image, (128,128), interpolation=cv2.INTER_AREA)
    out = {
        "Mean Intensity": float(np.mean(image)),
        "Std Intensity": float(np.std(image)),
        "Min Intensity": float(np.min(image)),
        "Max Intensity": float(np.max(image)),
        "Median Intensity": float(np.median(image))
    }
    q = (image//16).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1,3], angles=[0,np.pi/4,np.pi/2,3*np.pi/4],
                        levels=16, symmetric=True, normed=True)
    out.update({
        "GLCM Contrast": float(graycoprops(glcm,"contrast").mean()),
        "GLCM Homogeneity": float(graycoprops(glcm,"homogeneity").mean()),
        "GLCM Energy": float(graycoprops(glcm,"energy").mean()),
        "GLCM Correlation": float(np.nan_to_num(graycoprops(glcm,"correlation").mean(),nan=0.0))
    })
    _, binary = cv2.threshold(image,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    contours,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c=max(contours,key=cv2.contourArea); area=float(cv2.contourArea(c))
        perimeter=float(cv2.arcLength(c,True)); x,y,w,h=cv2.boundingRect(c)
        aspect=float(w/h) if h else 0.0
        circularity=float(4*np.pi*area/perimeter**2) if perimeter else 0.0
    else: area=perimeter=aspect=circularity=0.0
    out.update({"Contour Area":area,"Contour Perimeter":perimeter,
                "Aspect Ratio":aspect,"Circularity":circularity,
                "Edge Density":float(np.count_nonzero(cv2.Canny(image,50,150))/image.size)})
    return out

def csv_result(name):
    p=RESULTS/name
    return pd.read_csv(p) if p.exists() else None

def saved_graph(name, caption):
    p=GRAPHS/name
    if p.exists(): st.image(str(p),caption=caption,use_container_width=True); return True
    return False

st.sidebar.markdown("## 🩻 X-Ray Vision")
st.sidebar.caption("Digital Image Processing Project")
pages=["Dashboard","Image Processing","Enhancement","Frequency Analysis","Segmentation",
       "Feature Extraction","Chest X-ray Classification","Model Evaluation","Dataset Explorer"]
page=st.sidebar.radio("NAVIGATION",pages)
st.sidebar.markdown("---")
st.sidebar.caption("Dataset: Chest X-Ray")
st.sidebar.caption("Classes: NORMAL / PNEUMONIA")

st.markdown('<div class="hero"><h1>Chest X-ray Image Analysis</h1><p>AI-Based Intelligent Image Processing and Analysis System · NORMAL vs PNEUMONIA</p></div>',unsafe_allow_html=True)

upload_pages=pages[1:7]
uploaded=st.sidebar.file_uploader("Upload a chest X-ray",type=["png","jpg","jpeg"]) if page in upload_pages else None
img=np.array(Image.open(uploaded).convert("L"),dtype=np.uint8) if uploaded else None

if page=="Dashboard":
    st.subheader("Project Overview")
    st.write("Explore Chest X-ray images through digital image processing, feature extraction and machine-learning classification.")
    summary=csv_result("project_summary.csv")
    if summary is not None:
        v=dict(zip(summary["Item"],summary["Result"]))
        cards=[("Images indexed",v.get("Total images indexed","—")),("Feature rows",v.get("Images with extracted features","—")),
               ("Selected model",v.get("Selected classifier","—")),("Test accuracy",f'{float(v["Test accuracy"]):.1%}' if "Test accuracy" in v else "—")]
    else: cards=[("Dataset","Chest X-ray"),("Classes","2"),("Processing stages","8"),("ML models","2")]
    cols=st.columns(4)
    for c,(a,b) in zip(cols,cards):
        with c: metric(a,b)
    st.markdown("### Project Workflow")
    stages=[("01","Dataset Analysis","Loading, class distribution and sample inspection"),
    ("02","Preprocessing","Grayscale, resizing, normalization, denoising and CLAHE"),
    ("03","Enhancement","Histogram equalization, filtering and sharpening"),
    ("04","Frequency Analysis","Fourier transform, frequency filters and JPEG compression"),
    ("05","Segmentation","Otsu, adaptive thresholding, Canny and morphology"),
    ("06","Feature Extraction","Intensity, GLCM texture, shape and edge descriptors"),
    ("07","Classification","Random Forest and Support Vector Machine"),
    ("08","Evaluation","Confusion matrix, classification report and ROC curve")]
    for i in range(0,len(stages),2):
        cols=st.columns(2)
        for c,(n,t,d) in zip(cols,stages[i:i+2]):
            with c:
                st.markdown(f'<div class="metric"><b>{n} · {t}</b><p style="color:#66788a">{d}</p></div>',unsafe_allow_html=True)
    st.markdown('<div class="notice"><b>Academic-use notice:</b> This is an educational prototype, not a clinically validated diagnostic system. Do not use it for medical decisions.</div>',unsafe_allow_html=True)

elif page=="Image Processing":
    st.subheader("Image Preprocessing")
    if img is None: st.info("Upload a chest X-ray using the sidebar.")
    else:
        resized=cv2.resize(img,(224,224),interpolation=cv2.INTER_AREA)
        normalized=resized.astype(np.float32)/255
        denoised=cv2.GaussianBlur(resized,(5,5),0)
        enhanced=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(denoised)
        cols=st.columns(3)
        for c,a,t in zip(cols,[img,resized,enhanced],["Original Grayscale","Resized 224 × 224","Denoised + CLAHE"]):
            with c: picture(a,t)
        cols=st.columns(3)
        for c,(a,b) in zip(cols,[("Width",f"{img.shape[1]} px"),("Height",f"{img.shape[0]} px"),("Normalized range",f"{normalized.min():.2f}–{normalized.max():.2f}")]):
            with c: metric(a,b)

elif page=="Enhancement":
    st.subheader("Histogram Processing, Filtering and Sharpening")
    if img is None: st.info("Upload a chest X-ray using the sidebar.")
    else:
        a=cv2.resize(img,(224,224)); eq=cv2.equalizeHist(a)
        st.markdown("#### Histogram comparison")
        fig,ax=plt.subplots(figsize=(10,3))
        ax.hist(a.ravel(),256,(0,256),alpha=.55,label="Original")
        ax.hist(eq.ravel(),256,(0,256),alpha=.55,label="Equalized")
        ax.set_xlabel("Pixel Intensity"); ax.set_ylabel("Frequency"); ax.legend()
        st.pyplot(fig); plt.close(fig)
        st.markdown("#### Filtering")
        filters=[a,cv2.blur(a,(5,5)),cv2.GaussianBlur(a,(5,5),0),cv2.medianBlur(a,5)]
        cols=st.columns(4)
        for c,x,t in zip(cols,filters,["Original","Mean Filter","Gaussian Filter","Median Filter"]):
            with c: picture(x,t)
        lap=cv2.Laplacian(a,cv2.CV_64F)
        sharp=np.clip(a.astype(float)-.5*lap,0,255).astype(np.uint8)
        unsharp=cv2.addWeighted(a,1.5,cv2.GaussianBlur(a,(5,5),1),-.5,0)
        cols=st.columns(3)
        for c,x,t in zip(cols,[a,sharp,unsharp],["Original","Laplacian Sharpening","Unsharp Masking"]):
            with c: picture(x,t)

elif page=="Frequency Analysis":
    st.subheader("Fourier Transform and Frequency-Domain Filtering")
    if img is None: st.info("Upload a chest X-ray using the sidebar.")
    else:
        a=cv2.resize(img,(224,224)); dft=cv2.dft(np.float32(a),flags=cv2.DFT_COMPLEX_OUTPUT)
        shifted=np.fft.fftshift(dft); mag=cv2.magnitude(shifted[:,:,0],shifted[:,:,1])
        spectrum=20*np.log(mag+1); rows,cols=a.shape; cy,cx=rows//2,cols//2
        radius=st.slider("Frequency filter radius",5,100,30)
        lowmask=np.zeros((rows,cols),np.float32); cv2.circle(lowmask,(cx,cy),radius,1,-1)
        def inverse(mask):
            f=np.fft.ifftshift(shifted*mask[:,:,None])
            r=cv2.idft(f,flags=cv2.DFT_SCALE|cv2.DFT_REAL_OUTPUT)
            return np.clip(r,0,255).astype(np.uint8)
        low=inverse(lowmask); high=inverse(1-lowmask)
        colsui=st.columns(2)
        with colsui[0]: picture(a,"Original X-ray"); picture(low,"Low-pass Filter")
        with colsui[1]: picture(spectrum,"Fourier Magnitude Spectrum"); picture(high,"High-pass Filter")
        st.markdown("#### JPEG Compression")
        quality=st.slider("JPEG quality",10,100,70)
        ok,encoded=cv2.imencode(".jpg",a,[cv2.IMWRITE_JPEG_QUALITY,quality])
        if ok:
            decoded=cv2.imdecode(encoded,cv2.IMREAD_GRAYSCALE)
            mse=float(np.mean((a.astype(float)-decoded.astype(float))**2))
            psnr=float("inf") if mse==0 else 10*np.log10(255**2/mse)
            ratio=a.nbytes/len(encoded)
            picture(decoded,f"JPEG Compressed · Quality {quality}")
            cols=st.columns(3)
            with cols[0]: metric("MSE",f"{mse:.3f}")
            with cols[1]: metric("PSNR","∞" if np.isinf(psnr) else f"{psnr:.2f} dB")
            with cols[2]: metric("Compression ratio",f"{ratio:.2f}:1")

elif page=="Segmentation":
    st.subheader("Segmentation, Edge Detection and Morphology")
    if img is None: st.info("Upload a chest X-ray using the sidebar.")
    else:
        a=cv2.resize(img,(224,224))
        threshold,otsu=cv2.threshold(a,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        adaptive=cv2.adaptiveThreshold(a,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,21,5)
        edges=cv2.Canny(a,50,150)
        st.write(f"Otsu threshold value: **{threshold:.0f}**")
        cols=st.columns(3)
        for c,x,t in zip(cols,[a,otsu,adaptive],["Original","Otsu Thresholding","Adaptive Thresholding"]):
            with c: picture(x,t)
        picture(edges,"Canny Edge Detection")
        size=st.select_slider("Morphological kernel size",[3,5,7,9],value=3)
        kernel=np.ones((size,size),np.uint8)
        ops=[otsu,cv2.erode(otsu,kernel),cv2.dilate(otsu,kernel),
             cv2.morphologyEx(otsu,cv2.MORPH_OPEN,kernel),
             cv2.morphologyEx(otsu,cv2.MORPH_CLOSE,kernel)]
        cols=st.columns(5)
        for c,x,t in zip(cols,ops,["Binary","Erosion","Dilation","Opening","Closing"]):
            with c: picture(x,t)
        contours,_=cv2.findContours(otsu.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        color=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR); cv2.drawContours(color,contours,-1,(0,255,0),1)
        st.write("External contours detected:",len(contours))
        picture(cv2.cvtColor(color,cv2.COLOR_BGR2RGB),"Contour Detection",cmap=None)

elif page=="Feature Extraction":
    st.subheader("Shape, Texture, Intensity and Edge Features")
    if img is None: st.info("Upload a chest X-ray using the sidebar.")
    else:
        result=features(img)
        df=pd.DataFrame({"Feature":list(result),"Value":list(result.values())})
        c1,c2=st.columns(2)
        with c1: picture(cv2.resize(img,(128,128)),"Image used for feature extraction")
        with c2: st.dataframe(df,use_container_width=True,hide_index=True)
        fig,ax=plt.subplots(figsize=(10,4)); ax.bar(df.Feature,df.Value)
        ax.set_ylabel("Feature Value"); ax.tick_params(axis="x",rotation=65); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        st.download_button("Download features CSV",df.to_csv(index=False).encode(), "uploaded_xray_features.csv","text/csv")

elif page=="Chest X-ray Classification":
    st.subheader("Chest X-ray Classification")
    st.write("Upload an image to extract the same handcrafted features used by the notebook model.")
    if img is None: st.info("Upload a chest X-ray using the sidebar.")
    else:
        picture(img,"Uploaded Chest X-ray")
        if not MODEL.exists():
            st.error(f"Model not found: {MODEL}. Run the notebook's model training and saving section first, then keep the generated models folder beside app.py.")
        elif st.button("Analyse X-ray",type="primary",use_container_width=True):
            try:
                bundle=joblib.load(MODEL)
                row=pd.DataFrame([features(img)])[bundle["feature_columns"]]
                pred=int(bundle["model"].predict(row)[0])
                probs=bundle["model"].predict_proba(row)[0]
                labels={v:k for k,v in bundle["label_map"].items()}
                name=labels[pred]
                st.markdown("### Classification Output")
                if name=="PNEUMONIA": st.warning("Model output: PNEUMONIA class")
                else: st.success("Model output: NORMAL class")
                c1,c2=st.columns(2)
                with c1: metric("Predicted class",name)
                with c2: metric("Selected model",bundle.get("selected_model","Saved model"))
                probdf=pd.DataFrame({"Class":["NORMAL","PNEUMONIA"],"Model score":probs}).set_index("Class")
                st.bar_chart(probdf)
                st.dataframe(probdf.reset_index(),use_container_width=True,hide_index=True)
                st.caption("Model scores are not clinical probabilities or a medical diagnosis.")
            except Exception as e: st.error(f"Classification failed: {e}")

elif page=="Model Evaluation":
    st.subheader("Model Performance and Evaluation")
    comparison=csv_result("validation_model_comparison.csv")
    final=csv_result("final_test_metrics.csv")
    if comparison is not None:
        st.markdown("#### Validation model comparison")
        st.dataframe(comparison,use_container_width=True,hide_index=True)
        metrics=[x for x in ["Accuracy","Precision","Recall","F1 Score","Balanced Accuracy","ROC-AUC"] if x in comparison]
        if metrics: st.bar_chart(comparison.set_index("Model")[metrics])
    else: st.info("Run the notebook model comparison section to generate validation metrics.")
    if final is not None:
        st.markdown("#### Final test-set metrics")
        st.dataframe(final,use_container_width=True,hide_index=True)
    else: st.info("Final test metrics will appear after running the notebook evaluation section.")
    st.markdown("#### Evaluation plots")
    found=False
    for filename,title in [("test_confusion_matrix.png","Confusion Matrix"),
                           ("test_roc_curve.png","ROC Curve"),
                           ("feature_selection_scores.png","Feature Selection Scores")]:
        found=saved_graph(filename,title) or found
    if not found: st.info("No saved evaluation plots found yet.")

elif page=="Dataset Explorer":
    st.subheader("Chest X-ray Dataset Explorer")
    data=csv_result("chest_xray_dataset_features.csv")
    summary=csv_result("project_summary.csv")
    if data is not None:
        st.write("Dataset-level extracted image features")
        st.dataframe(data.head(100),use_container_width=True)
        if {"Dataset","Class"}.issubset(data.columns):
            distribution=pd.crosstab(data.Dataset,data.Class)
            st.markdown("#### Images by split and class")
            st.dataframe(distribution,use_container_width=True)
            st.bar_chart(distribution)
        st.download_button("Download feature dataset CSV",data.to_csv(index=False).encode(),
                           "chest_xray_dataset_features.csv","text/csv")
    else:
        st.info("Run Step 9 in the notebook to generate outputs/results/chest_xray_dataset_features.csv.")
    if summary is not None:
        st.markdown("#### Project summary")
        st.dataframe(summary,use_container_width=True,hide_index=True)

st.markdown("---")
st.caption("Chest X-ray Digital Image Processing Project · Academic demonstration only")
