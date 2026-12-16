import os, io
import streamlit as st
from PIL import Image
import pipeline as P

st.set_page_config(page_title="Wiring Panel Analyzer", page_icon="🔌", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1300px;}
h1 {font-weight: 700; letter-spacing: -0.5px;}
.metric-card {background:#f3f6fb; border:1px solid #e3e9f3; border-radius:12px; padding:14px 18px;}
.metric-card .v {font-size:28px; font-weight:700; color:#1d4ed8;}
.metric-card .l {font-size:13px; color:#6b7280;}
.legend span {display:inline-block; margin-right:18px; font-size:13px; color:#4b5563;}
.dot {display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:6px; vertical-align:middle;}
</style>
""", unsafe_allow_html=True)

st.title("🔌 Wiring Panel Analyzer")


# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    models_dir = st.text_input("Models folder (.pth files)", "models")
    found = P.find_models(models_dir) if os.path.isdir(models_dir) else []
    names = {os.path.basename(p): p for p in found}
    if not found:
        st.warning("No .pth files found. Copy your RF-DETR checkpoints into the models folder.")
    chosen = st.multiselect("Models to use", list(names), default=list(names)[:1],
                            help="One model = faster. Several = merged (slower on CPU).")
    method_label = st.radio("Component detection method",
                            ["Merge models (default)", "Ensemble (WBF)"],
                            help="Ensemble = weighted boxes fusion across the selected models (needs 2 or more models).")
    method = "wbf" if method_label.startswith("Ensemble") else "merge"
    wbf_iou = st.slider("Ensemble IoU", 0.3, 0.8, 0.55, 0.05, disabled=(method != "wbf"),
                        help="Boxes from different models overlapping more than this are fused into one")
    if method == "wbf" and len(chosen) < 2:
        st.warning("Ensemble needs at least 2 models selected.")
    st.divider()
    merge_gap = st.slider("Wire merge gap", 0.005, 0.06, 0.02, 0.005,
                          help="Max gap (as % of image diagonal) to join broken wire pieces")
    max_dist = st.slider("Endpoint → component distance", 0.005, 0.08, 0.03, 0.005,
                         help="How far outside a box an endpoint can be and still match it")

use_green = True
use_black = True
@st.cache_resource(show_spinner="Loading model…")
def get_model(path):
    return P.load_model(path)


uploaded = st.file_uploader("Upload panel image", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded is None:
    st.info("Upload an image to start.")
    st.stop()

img = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
cache_key = (uploaded.name, uploaded.size, tuple(chosen), method, wbf_iou, use_green, use_black, merge_gap, max_dist)

left, right = st.columns([1, 3])
with left:
    st.image(img, caption=f"{uploaded.name}  ({img.width}×{img.height})", use_container_width=True)
    run = st.button("Analyze panel", type="primary", use_container_width=True, disabled=not chosen)

if run:
    with st.spinner("Detecting components…"):
        models = {n: get_model(names[n]) for n in chosen}
        comps = P.detect_components(img, models, method=method, wbf_iou=wbf_iou)
    with st.spinner("Segmenting wires and matching endpoints…"):
        wires, df = P.run_wires(img, comps, use_green, use_black, merge_gap, max_dist)
    st.session_state["res"] = (cache_key, comps, wires, df)

res = st.session_state.get("res")
if not res or res[0] != cache_key:
    with right:
        st.info("Press **Analyze panel**." if not res else "Settings or image changed — press **Analyze panel** again.")
    st.stop()

_, comps, wires, df = res
ok = df[df["Status"] == "OK"]

with right:
    c1, c2, c3, c4 = st.columns(4)
    for col, val, lab in ((c1, len(comps), "Components"), (c2, len(wires), "Wires"),
                          (c3, len(ok), "Connections (OK)"), (c4, len(df) - len(ok), "Need review")):
        col.markdown(f'<div class="metric-card"><div class="v">{val}</div><div class="l">{lab}</div></div>',
                     unsafe_allow_html=True)
    st.write("")
    tab1, tab2, tab3 = st.tabs(["Result image", "Components (" + ("Ensemble" if method == "wbf" and len(chosen) > 1 else "Merged") + ")", "Connectivity table"])
    with tab1:
        st.markdown('<div class="legend"><span><i class="dot" style="background:#00c800"></i>Endpoint matched</span>'
                    '<span><i class="dot" style="background:#ff0000"></i>No component found</span>'
                    '<span><i class="dot" style="background:#146eff"></i>Component box</span></div>',
                    unsafe_allow_html=True)
        out = P.draw(img, comps, wires)
        st.image(out, use_container_width=True)
        buf = io.BytesIO(); Image.fromarray(out).save(buf, "PNG")
        st.download_button("Download result image", buf.getvalue(), "connectivity_result.png", "image/png")
    with tab2:
        st.image(P.draw(img, comps, wires, show_wires=False), use_container_width=True)
    with tab3:
        st.subheader("Connections (Component 1 — Wire — Component 2)")
        st.dataframe(ok[["Component 1", "Wire", "Component 2"]],
                     use_container_width=True, hide_index=True)
        with st.expander(f"Full table ({len(df)} wires)"):
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.write(df["Status"].value_counts().rename_axis("Status").reset_index(name="Count"))
        st.download_button("Download CSV", df.to_csv(index=False).encode(), "connectivity_table.csv", "text/csv")
