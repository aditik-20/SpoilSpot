# SpoilSpot

## Set up the presentation demo

1. From Google Drive, open `My Drive/SpoilSpot/freshness44/phase_03_training/cnn_v1_epochs/`.
2. Download `epoch_0008.pt` and `config.json`. Put both in the extracted project's `model` folder.
3. Open PowerShell in the folder containing `app.py`. Run these commands with Python 3.11 or 3.12 installed.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The browser opens the local dashboard. Upload a photo of one item and select **Analyze photo**. To stop the app, press Ctrl+C in PowerShell.

The app runs inference on CPU and uses the same EXIF orientation correction, RGB conversion, and 224 × 224 resize as the Colab evaluation. The dashboard reports visible appearance from 21 supported produce types. Results shown under **Held-out test results** are from the existing Freshness44 evaluation. The model files are expected to come from your own training run.
