# X-Ray Intelligence
## AI-Based Intelligent Image Processing and Analysis System

**Course:** DSC4019 – Digital Image Processing

X-Ray Intelligence is an academic Streamlit application demonstrating chest X-ray image processing, feature extraction, and machine-learning classification for two dataset labels: `NORMAL` and `PNEUMONIA`.

> **Important:** This is an academic research prototype, not a clinical diagnostic tool. It must not be used to make medical decisions.

## Features
- Dataset explorer for the Chest X-Ray Images (Pneumonia) dataset
- Image preprocessing: grayscale conversion, resizing, normalization, Gaussian smoothing, and CLAHE
- Enhancement and filtering: histogram equalization, mean, Gaussian, median, Laplacian sharpening, and unsharp masking
- Frequency-domain analysis: Fourier spectrum, low-pass and high-pass filtering
- JPEG compression comparison with MSE and PSNR
- Segmentation: Otsu thresholding, adaptive thresholding, Canny edges, and morphology
- Texture, shape, and intensity feature extraction
- Saved-model inference and model evaluation dashboards

## Project structure
```text
DSC4019_PROJECT/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── DSC4019_Image_Analysis.ipynb
├── models/
│   └── chest_xray_feature_classifier.joblib
├── outputs/
│   ├── graphs/
│   └── results/
└── chest_xray/                 # Dataset kept out of Git
    ├── train/
    ├── test/
    └── val/
```

The notebook filename may differ; keep your actual notebook filename.

## Dataset
Download the Chest X-Ray Images (Pneumonia) dataset from Kaggle:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Extract it so that `chest_xray/train`, `chest_xray/test`, and `chest_xray/val` are beside `app.py`.

The dataset is intentionally excluded from this Git repository because it contains thousands of image files and is large. The app can still run without the dataset; the Dataset Explorer will show a message if the folder is absent.

## Run locally
Use Python 3.10 or 3.11 in a virtual environment if possible.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Train and connect the model
1. Open the Jupyter notebook and run its cells in order.
2. Ensure the training feature extraction, validation model comparison, official test evaluation, and model-saving cells complete successfully.
3. Confirm the notebook creates:
   - `models/chest_xray_feature_classifier.joblib`
   - `outputs/results/official_test_metrics.csv`
   - `outputs/results/model_comparison_validation.csv`
   - `outputs/results/official_test_predictions.csv`
   - `outputs/graphs/official_test_confusion_matrix.png`
4. Put the generated `models/` and relevant `outputs/` files beside `app.py`.

The model file is needed for live classification. Evaluation files are needed to populate the evaluation dashboard. Do not commit generated files until you have checked that they exist and are appropriate to share.

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub.
2. Sign in to Streamlit Community Cloud using your GitHub account.
3. Create a new app, select this repository and branch, and set the main file path to `app.py`.
4. Deploy and test the generated public URL.

For deployment, the model and evaluation artifacts must be committed to the repository or downloaded by the app from a suitable hosted storage location. Do not upload the chest X-ray dataset to GitHub.

## Technologies
Python, Streamlit, OpenCV, NumPy, Pandas, Matplotlib, scikit-image, scikit-learn, joblib, and Pillow.
