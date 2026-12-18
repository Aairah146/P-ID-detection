import io
import glob
import os
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

Image.MAX_IMAGE_PIXELS = None 

st.set_page_config(page_title="P&ID Symbol Detector", layout="wide")

BASE_DIR = Path(__file__).parent
BUNDLED_DIR = BASE_DIR / "model"   

@st.cache_resource(show_spinner="Loading model...")
def load_model(xml_path: str):
    from model_api.models import Model
    return Model.create_model(xml_path)


def find_xml(folder: str):
    hits = glob.glob(os.path.join(folder, "**", "model.xml"), recursive=True)
    return hits[0] if hits else None


def resolve_bundled_model():
    """Find model.xml inside ./model (extracted folder, or a .zip that is unzipped once)."""
    out = BASE_DIR / "_model_extracted"
    for folder in (BUNDLED_DIR, out):
        if folder.is_dir():
            xml = find_xml(str(folder))
            if xml:
                return xml
    for folder in (BUNDLED_DIR, BASE_DIR):
        if folder.is_dir():
            zips = sorted(folder.glob("*.zip"))
            if zips:
                with zipfile.ZipFile(zips[0]) as z:
                    z.extractall(out)
                xml = find_xml(str(out))
                if xml:
                    return xml
    for d in BASE_DIR.iterdir():
        if d.is_dir() and not d.name.startswith((".", "_")) and d.name != "__pycache__":
            xml = find_xml(str(d))
            if xml:
                return xml
    return None

def get_dets(res):
    if hasattr(res, "objects"):
        return [(o.xmin, o.ymin, o.xmax, o.ymax, o.score, o.str_label) for o in res.objects]
    return [(*b, s, l) for b, s, l in zip(res.bboxes, res.scores, res.label_names)]


def tile_positions(length, tile, step):
    """Start offsets so tiles cover the whole axis, incl. the last edge."""
    if length <= tile:
        return [0]
    xs = list(range(0, length - tile + 1, step))
    if xs[-1] != length - tile:
        xs.append(length - tile)
    return xs


def detect_tiled(model, img, tile, overlap, conf, iou, skip_blank=True, progress=None):
    H, W = img.shape[:2]
    step = max(int(tile * (1 - overlap)), 1)
    ys, xs = tile_positions(H, tile, step), tile_positions(W, tile, step)
    total, done, skipped = len(ys) * len(xs), 0, 0

    boxes, scores, labels = [], [], []
    for y in ys:
        for x in xs:
            crop = img[y:y + tile, x:x + tile]
            if crop.size:
              
                if skip_blank and crop.std() < 2.0:
                    skipped += 1
                else:
                    for x1, y1, x2, y2, s, l in get_dets(model(crop)):
                        if s < conf:
                            continue
                        boxes.append([int(x1 + x), int(y1 + y), int(x2 - x1), int(y2 - y1)])
                        scores.append(float(s))
                        labels.append(l)
            done += 1
            if progress:
                progress(done / total)

    stats = {"tiles": total, "skipped": skipped}
    if not boxes:
        return [], stats
    keep = cv2.dnn.NMSBoxes(boxes, scores, conf, iou)
    keep = np.array(keep).flatten() if len(keep) else []
    return [(boxes[i], scores[i], labels[i]) for i in keep], stats


def draw(img, dets, thickness=3, font_scale=0.8):
    out = img.copy()
    for (x, y, w, h), s, l in dets:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), thickness)
        cv2.putText(out, f"{l} {s:.2f}", (x, max(y - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), 2)
    return out


def to_jpg_bytes(bgr, quality=92):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def preview(bgr, max_w=2000):
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv2.resize(bgr, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


st.title("P&ID Symbol Detector")
st.caption("Upload a P&ID and get the detected symbols back, tiled automatically for large drawings.")

xml_path = resolve_bundled_model()

with st.sidebar:
    st.header("Settings")
    TILE = st.number_input("Tile size (px)", 128, 4096, 640, 32)
    OVERLAP = st.slider("Tile overlap", 0.0, 0.6, 0.25, 0.05,
                        help="Lower overlap = fewer tiles = faster. 0.15-0.25 is a good range.")
    CONF = st.slider("Confidence threshold", 0.05, 0.99, 0.30, 0.05)
    IOU = st.slider("NMS IoU threshold", 0.1, 0.9, 0.40, 0.05)
    SKIP_BLANK = st.checkbox("Skip blank tiles (faster)", value=True)
    AUTO_ROTATE = st.checkbox("Rotate portrait images 90°", value=True)

    with st.expander("Use a different model (optional)"):
        model_zip = st.file_uploader("Geti model zip", type=["zip"])
        model_dir = st.text_input("...or extracted model folder path")
        if model_zip is not None:
            extract_to = os.path.join(tempfile.gettempdir(),
                                      "geti_model_" + str(abs(hash(model_zip.name + str(model_zip.size)))))
            if not os.path.isdir(extract_to):
                with zipfile.ZipFile(io.BytesIO(model_zip.getvalue())) as z:
                    z.extractall(extract_to)
            xml_path = find_xml(extract_to) or xml_path
        elif model_dir.strip():
            xml_path = find_xml(model_dir.strip()) or xml_path

if xml_path is None:
    st.error("No model found. Create a folder named `model` next to app.py and put your Geti model "
             "zip (or the extracted folder) inside it, then refresh.")
    st.stop()

model = load_model(xml_path)
st.sidebar.success("Model ready")

files = st.file_uploader("Upload P&ID image(s)", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                         accept_multiple_files=True)

if files and st.button("Run detection", type="primary"):
    for f in files:
        st.divider()
        st.subheader(f.name)

        pil = Image.open(f).convert("RGB")
        if AUTO_ROTATE and pil.height > pil.width:
            pil = pil.rotate(-90, expand=True)
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        H, W = img.shape[:2]

        t0 = time.time()
        bar = st.progress(0.0, text=f"Running tiles on {W}x{H} image...")
        dets, stats = detect_tiled(model, img, int(TILE), OVERLAP, CONF, IOU, SKIP_BLANK,
                                   progress=lambda p: bar.progress(p, text=f"Running tiles... {int(p*100)}%"))
        bar.empty()
        elapsed = time.time() - t0

        result = draw(img, dets)
        st.success(f"{len(dets)} detections  |  {W}x{H}px  |  {stats['tiles']} tiles "
                   f"({stats['skipped']} blank skipped)  |  {elapsed:.1f}s")

        left, right = st.columns([3, 1])
        with left:
            st.image(preview(result), caption="Annotated result (downscaled preview; download for full-res)",
                     use_container_width=True)
        df = pd.DataFrame(
            [{"label": l, "score": round(s, 3), "x": b[0], "y": b[1], "w": b[2], "h": b[3]}
             for b, s, l in dets]
        )
        with right:
            if len(df):
                st.write("**Count per symbol**")
                st.dataframe(df["label"].value_counts().rename("count"), use_container_width=True)

        if len(df):
            with st.expander("All detections"):
                st.dataframe(df, use_container_width=True)

        base = os.path.splitext(f.name)[0]
        c1, c2 = st.columns(2)
        c1.download_button("Download annotated image", to_jpg_bytes(result),
                           file_name=f"result_{base}.jpg", mime="image/jpeg", key=f"img_{f.name}")
        if len(df):
            c2.download_button("Download detections CSV", df.to_csv(index=False).encode(),
                               file_name=f"detections_{base}.csv", mime="text/csv", key=f"csv_{f.name}")
