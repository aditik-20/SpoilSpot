import csv
import hashlib
import json
from html import escape
from io import BytesIO
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision import transforms


class SpoilSpotCNN(nn.Module):
    def __init__(self, num_produce_types):
        super().__init__()
        layers = []
        in_channels = 3
        for channels in (32, 64, 128, 192):
            layers.extend([
                nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            in_channels = channels

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.25)
        self.produce_head = nn.Linear(in_channels, num_produce_types)
        self.condition_head = nn.Linear(in_channels, 2)

    def forward(self, images):
        features = self.dropout(self.pool(self.features(images)).flatten(1))
        return self.produce_head(features), self.condition_head(features)


@st.cache_resource
def load_model(checkpoint_path, produce_count, checkpoint_modified):
    model = SpoilSpotCNN(produce_count)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def predict(model, photo, image_size):
    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    produce, condition = model(preprocess(photo).unsqueeze(0))
    return produce[0].softmax(dim=0).tolist(), condition[0].softmax(dim=0).tolist()


def show_test_results(comparison_path):
    st.divider()
    st.subheader("Held-out performance")
    st.caption("Freshness44 · Epoch 8 · 8,042 test photos")
    columns = st.columns(3)
    columns[0].metric("Produce accuracy", "89.36%")
    columns[1].metric("Condition accuracy", "91.30%")
    columns[2].metric("Both answers correct", "82.70%")

    if comparison_path.is_file():
        try:
            with comparison_path.open(encoding="utf-8-sig", newline="") as file:
                comparison = {row["split"]: row for row in csv.DictReader(file)}
            table = {
                "Split": ["Training", "Validation", "Held-out test"],
                "Images": [],
                "Produce accuracy": [],
                "Condition accuracy": [],
                "Both correct": [],
            }
            for split in ("train", "validation", "test"):
                row = comparison[split]
                table["Images"].append(f"{int(row['images']):,}")
                table["Produce accuracy"].append(f"{float(row['produce_accuracy']):.2%}")
                table["Condition accuracy"].append(f"{float(row['condition_accuracy']):.2%}")
                table["Both correct"].append(f"{float(row['both_correct']):.2%}")
        except (OSError, KeyError, ValueError):
            st.warning("Could not read split_accuracy_comparison.csv. Use the file exported by the Colab evaluation cell.")
        else:
            with st.expander("Training, validation, and test comparison"):
                st.table(table)



STYLES = """
<style>
.stApp {
  background: #f2f1e8;
  background-image: radial-gradient(ellipse at 80% 0%, #e0ead8, transparent 48%);
  color: #1c2b22;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 76rem; padding: 2.5rem 2rem 4rem; }
[data-testid="stMain"] :is(h2,h3,label,small,p), [data-testid="stMetric"] * {
  color: #263c2f;
}
.spoil-hero {
  border-bottom: 1px solid #bcc9b8;
  padding: 1.2rem 0 2rem;
  margin-bottom: 1.6rem;
  animation: enter .45s ease-out both;
}
.spoil-hero h1 {
  font: 500 clamp(3.7rem, 9vw, 7.2rem)/.92 Georgia, serif;
  letter-spacing: -.075em;
  color: #17362a;
  margin: 0;
  padding: 0;
}
.spoil-hero p { color: #506356; margin: .9rem 0 0; font-size: 1rem; }
.st-key-photo_panel {
  background: #e6ebdf; border: 1px solid #c6d1c4; border-radius: 1.2rem;
  padding: 1.35rem;
}
.st-key-result_panel {
  background: #17362b; border: 1px solid #214538; border-radius: 1.2rem;
  padding: 1.35rem; min-height: 23rem;
}
.st-key-result_panel :is(p,small,summary,span) { color: #e0ead9 !important; }
.st-key-result_panel [data-testid="stExpander"] details,
.st-key-result_panel [data-testid="stExpander"] summary {
  background: #214337 !important; border-color: #4b6856 !important;
}
[data-testid="stFileUploaderDropzone"] {
  background: #f9faf5; border: 1px dashed #8ea58f; border-radius: .8rem;
}
[data-testid="stFileUploaderDropzoneInstructions"] * { color: #344b3b !important; }
.st-key-photo_panel [data-testid="stBaseButton-primary"] {
  background: #20543c; border-color: #20543c; border-radius: .62rem;
  transition: background .2s ease, transform .2s ease;
}
.st-key-photo_panel [data-testid="stBaseButton-primary"]:hover {
  background: #2f694c; transform: translateY(-2px);
}
.st-key-photo_panel [data-testid="stBaseButton-primary"] * { color: #fff !important; }
.st-key-photo_panel [data-testid="stImage"] img {
  border-radius: .8rem; object-fit: contain;
  animation: enter .35s ease-out both;
}
.empty-photo {
  display: grid; place-content: center; text-align: center; min-height: 12rem;
  border: 1px solid #c4d1c2; border-radius: .8rem;
  color: #506356; background: repeating-linear-gradient(135deg,#e6ebdf 0 20px,#e2e9dd 20px 40px);
}
.result-title { color: #d3e6ca; font-size: .85rem; font-weight: 650; margin: 0 0 1rem; }
.inspection-result { animation: enter .45s ease-out both; }
.inspection-result h2 {
  color: #fffbed !important; font: 500 clamp(2.6rem, 5vw, 4.2rem)/1 Georgia, serif;
  letter-spacing: -.05em; margin: 0 0 .6rem; padding: 0;
}
.st-key-result_panel .condition-pill {
  display: inline-flex; color: #203a2a !important; background: #dcebc6;
  border-radius: 999px; padding: .4rem .65rem; font-size: .85rem; font-weight: 650;
}
.st-key-result_panel .condition-pill.review { background: #f8d5a8; color: #4e3321 !important; }
.score-group { margin: 1.15rem 0; }
.score-group h4 { color: #e0ead9 !important; font-size: .82rem; margin: 0 0 .35rem; }
.score-row { font-size: .84rem; margin: .55rem 0; }
.score-label { display: flex; justify-content: space-between; gap: 1rem; }
.score-track { height: .35rem; margin-top: .25rem; border-radius: 1rem; background: #3c594a; overflow: hidden; }
.score-fill {
  display: block; height: 100%; background: #b9dc8e;
  transform-origin: left; animation: fill .65s cubic-bezier(.2,.8,.2,1) both;
}
[data-testid="stMetric"] {
  padding: .8rem 1rem; border: 1px solid #c9d4c4; border-radius: .8rem; background: #fafbf6;
}
@keyframes enter { from { opacity: 0; transform: translateY(9px); } to { opacity: 1; transform: translateY(0); } }
@keyframes fill { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 1.8rem 1rem 3rem; }
  .st-key-result_panel { min-height: initial; }
}
@media (prefers-reduced-motion: reduce) {
  .spoil-hero, .inspection-result, .score-fill, .st-key-photo_panel [data-testid="stImage"] img {
    animation: none !important;
  }
}



</style>
"""


def score_rows(names, scores, indices):
    rows = []
    for index in indices:
        name = escape(names[index].replace("_", " ").title())
        percent = f"{scores[index]:.1%}"
        rows.append(
            f'<div class="score-row"><div class="score-label"><span>{name}</span>'
            f'<span>{percent}</span></div><div class="score-track" aria-hidden="true">'
            f'<span class="score-fill" style="width:{percent}"></span></div></div>'
        )
    return "".join(rows)


def show_prediction(produce_names, condition_names, produce_scores, condition_scores):
    top = sorted(range(len(produce_names)), key=produce_scores.__getitem__, reverse=True)[:3]
    condition_index = max(range(len(condition_names)), key=condition_scores.__getitem__)
    name = escape(produce_names[top[0]].replace("_", " ").title())
    fresh = condition_names[condition_index] == "fresh"
    condition = "Fresh-looking" if fresh else "Visible spoilage suspected"
    style = "" if fresh else " review"

    st.markdown(
        f'<div class="inspection-result"><h2>{name}</h2>'
        f'<span class="condition-pill{style}">{condition}</span>'
        f'<div class="score-group"><h4>Produce matches</h4>'
        f'{score_rows(produce_names, produce_scores, top)}</div>'
        f'<div class="score-group"><h4>Condition scores</h4>'
        f'{score_rows(condition_names, condition_scores, range(len(condition_names)))}</div></div>',
        unsafe_allow_html=True,
    )
    st.caption("Scores show the model’s preference among its trained classes.")


def main():
    st.set_page_config(page_title="SpoilSpot", page_icon="🍏", layout="wide")
    st.markdown("""
    <style>
    [data-testid="stSidebar"] {
        display: none !important;
    }
    </style>
    """, unsafe_allow_html=True)

    nav1, nav2 = st.columns(2)

    with nav1:
        st.page_link("app.py", label="🍏 App", use_container_width=True)

    with nav2:
        st.page_link(
            "pages/2_Compare_Images.py",
            label="🖼️ Compare Images",
            use_container_width=True
        )

    st.divider()
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown(
        '<header class="spoil-hero"><h1>SpoilSpot</h1>'
        '<p>Identify produce and check for visible spoilage.</p></header>',
        unsafe_allow_html=True,
    )

    files_dir = Path(__file__).resolve().parent / "model"
    comparison_path = files_dir / "split_accuracy_comparison.csv"
    config_path = files_dir / "config.json"
    checkpoint_path = files_dir / "epoch_0008.pt"

    missing = [path.name for path in (config_path, checkpoint_path) if not path.is_file()]
    if missing:
        st.info("Add these files to the model folder beside app.py: " + ", ".join(missing))
        show_test_results(comparison_path)
        return

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        produce_names = config["produce_names"]
        condition_names = config["condition_names"]
        image_size = config["image_size"]
        if len(produce_names) != 21 or set(condition_names) != {"fresh", "rotten"} or image_size != 224:
            raise ValueError("Expected the SpoilSpot Epoch 8 configuration.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Could not read the model configuration: {error}")
        return

    photo_column, result_column = st.columns([1.2, 1], gap="medium")
    saved_result = None
    with photo_column, st.container(key="photo_panel"):
        upload = st.file_uploader(
            "Upload one fruit or vegetable", type=["jpg", "jpeg", "png", "webp"]
        )
        if upload is None:
            st.markdown('<div class="empty-photo">Photo preview</div>', unsafe_allow_html=True)
        else:
            contents = upload.getvalue()
            photo_id = hashlib.sha256(contents).hexdigest()
            try:
                with Image.open(BytesIO(contents)) as source:
                    photo = ImageOps.exif_transpose(source).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                st.error("Could not open this image. Try a JPG, PNG, or WebP photo.")
            else:
                st.image(ImageOps.contain(photo, (720, 480)), use_container_width=True)
                if st.button("Analyze photo", type="primary"):
                    try:
                        with st.spinner("Analyzing photo…"):
                            model = load_model(
                                str(checkpoint_path), len(produce_names), checkpoint_path.stat().st_mtime_ns
                            )
                            produce_scores, condition_scores = predict(model, photo, image_size)
                            st.session_state.result = (photo_id, produce_scores, condition_scores)
                    except (OSError, RuntimeError, KeyError, ValueError) as error:
                        st.session_state.pop("result", None)
                        st.error(f"Could not run the saved checkpoint: {error}")

                prediction = st.session_state.get("result")
                if prediction and prediction[0] == photo_id:
                    saved_result = prediction[1:]

    with result_column, st.container(key="result_panel"):
        st.markdown('<div class="result-title">Inspection result</div>', unsafe_allow_html=True)
        if saved_result is None:
            st.markdown("Upload a photo and select **Analyze photo** to see the result.")
        else:
            show_prediction(produce_names, condition_names, *saved_result)

    show_test_results(comparison_path)


if __name__ == "__main__":
    main()
