import hashlib
import json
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


def show_test_results():
    st.divider()
    st.subheader("Held-out test results")
    st.caption("Freshness44 · Epoch 8 · 8,042 test photos")
    columns = st.columns(3)
    columns[0].metric("Produce accuracy", "89.36%")
    columns[1].metric("Condition accuracy", "91.30%")
    columns[2].metric("Both answers correct", "82.70%")


def main():
    st.set_page_config(page_title="SpoilSpot", page_icon="🍏", layout="centered")
    st.markdown("""
<style>
.stApp { background: radial-gradient(ellipse at top center, #fcf9ef 0%, #f2eddd 100%); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 54rem; padding-top: 3rem; }
.produce-bg { position: fixed; inset: 0; pointer-events: none; overflow: hidden; opacity: .085; }
.produce-bg span { position: absolute; font-size: clamp(5rem, 14vw, 13rem); }
.produce-bg span:nth-child(1) { top: 8%; left: 0; transform: rotate(-24deg); }
.produce-bg span:nth-child(2) { top: 25%; right: 0; transform: rotate(16deg); }
.produce-bg span:nth-child(3) { bottom: 4%; left: 0; transform: rotate(12deg); }
.produce-bg span:nth-child(4) { bottom: 0; right: 0; transform: rotate(-16deg); }
.spoilspot-title { text-align: center; padding: 1rem 0 1.5rem; color: #3E6245; }
.spoilspot-title h1 { font-family: Georgia, serif; font-size: clamp(3.5rem, 10vw, 6rem);
  font-weight: 700; letter-spacing: -.07em; line-height: 1; margin: 0 0 .7rem; color: inherit; }
.spoilspot-title p { color: #607363; margin: 0; }
[data-testid="stFileUploaderDropzone"] { background: #fffdf6; border: 1px dashed #96a489;
  border-radius: 1rem; padding: 1.25rem; }
[data-testid="stMetric"] { background: #fffdf7; border: 1px solid #e0dccd;
  border-radius: .85rem; padding: .75rem; }
[data-testid="stImage"] img { border-radius: .85rem; }
@media (max-width: 700px) { .produce-bg { opacity: .045; } }
/* Readable text on the cream background */
[data-testid="stMain"] {
  color: #283b2e;
}

[data-testid="stMain"] :is(h2, h3, h4, label, small),
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] [data-testid="stCaptionContainer"] p,
[data-testid="stMain"] [data-testid="stMetricLabel"] p,
[data-testid="stMain"] [data-testid="stMetricValue"],
[data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] * {
  color: #283b2e !important;
}
/* Prediction details panel */
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {
  background-color: #fffdf6 !important;
  color: #283b2e !important;
}

[data-testid="stExpander"] :is(p, strong, small, pre, code),
[data-testid="stExpander"] [data-testid="stText"],
[data-testid="stExpander"] [data-testid="stText"] * {
  color: #283b2e !important;
  opacity: 1 !important;
}

</style>
<div class="produce-bg" aria-hidden="true"><span>🍏</span><span>🍊</span><span>🍌</span><span>🍅</span></div>
<div class="spoilspot-title"><h1>SpoilSpot</h1>
<p>Identify produce and check for visible spoilage.</p></div>
""", unsafe_allow_html=True)

    files_dir = Path(__file__).resolve().parent / "model"
    config_path = files_dir / "config.json"
    checkpoint_path = files_dir / "epoch_0008.pt"
    missing = [path.name for path in (config_path, checkpoint_path) if not path.is_file()]
    if missing:
        st.info("Add these files to the model folder beside app.py: " + ", ".join(missing))
        show_test_results()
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

    upload = st.file_uploader("Upload a photo of one fruit or vegetable", type=["jpg", "jpeg", "png", "webp"])
    if upload is not None:
        contents = upload.getvalue()
        photo_id = hashlib.sha256(contents).hexdigest()
        try:
            with Image.open(BytesIO(contents)) as source:
                photo = ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            st.error("Could not open this image. Try a JPG, PNG, or WebP photo.")
            return

        if st.button("Analyze photo", type="primary"):
            try:
                with st.spinner("Analyzing photo…"):
                    model = load_model(str(checkpoint_path), len(produce_names), checkpoint_path.stat().st_mtime_ns)
                    produce_scores, condition_scores = predict(model, photo, image_size)
                    st.session_state.result = (photo_id, produce_scores, condition_scores)
            except (OSError, RuntimeError, KeyError, ValueError) as error:
                st.error(f"Could not run the saved checkpoint: {error}")
                return

        preview, result = st.columns(2)
        preview.image(ImageOps.contain(photo, (650, 460)), caption="Uploaded photo", use_container_width=True)
        saved = st.session_state.get("result")
        if saved and saved[0] == photo_id:
            _, produce_scores, condition_scores = saved
            top = sorted(range(len(produce_scores)), key=produce_scores.__getitem__, reverse=True)[:3]
            condition_index = max(range(len(condition_scores)), key=condition_scores.__getitem__)
            condition = condition_names[condition_index]
            result.metric("Produce type", produce_names[top[0]].replace("_", " ").title())
            result.metric("Visible condition", "Fresh-looking" if condition == "fresh" else "Spoilage suspected")
            with st.expander("Prediction details"):
                st.markdown("**Top produce predictions**")
                for index in top:
                    st.text(f"{produce_names[index].replace('_', ' ')}  {produce_scores[index]:.1%}")
                st.markdown("**Condition scores**")
                for name, score in zip(condition_names, condition_scores):
                    st.text(f"{name.title()}  {score:.1%}")
                st.caption("Scores show the model’s preference among its trained classes.")

    show_test_results()


if __name__ == "__main__":
    main()
