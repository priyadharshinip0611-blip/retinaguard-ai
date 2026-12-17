"""RetinaGuard AI - Streamlit demo.   Run:  ARTIFACTS=artifacts streamlit run app.py"""
import os, numpy as np, streamlit as st, pandas as pd
from PIL import Image
from retinaguard import GRADES
from retinaguard.infer import Predictor

st.set_page_config(page_title="RetinaGuard AI", page_icon="👁", layout="wide")
st.title("RetinaGuard AI")
st.caption("Reliability-aware diabetic retinopathy grading: quality gate · ensemble · conformal grade range · Grad-CAM · triage. "
           "Research prototype - not a medical device, not a diagnosis.")

@st.cache_resource
def load(path): return Predictor(path)

art = st.sidebar.text_input("Artifacts folder", os.environ.get("ARTIFACTS", "artifacts"))
try: P = load(art)
except Exception as e: st.error(f"Could not load artifacts from '{art}': {e}"); st.stop()
st.sidebar.write("Backbones:", ", ".join(P.names)); st.sidebar.write(f"Conformal target coverage: {1-P.cal['alpha']:.0%}")
f = st.file_uploader("Upload a retinal fundus image", type=["png", "jpg", "jpeg", "tif"])
if f:
    r = P.predict(np.array(Image.open(f).convert("RGB")))
    col = {"ACCEPT": "green", "REFER": "orange", "RETAKE": "red"}[r["triage"]]
    msg = {"ACCEPT": "Reliable enough to auto-grade.", "REFER": "Uncertain - send to an ophthalmologist.",
           "RETAKE": f"Image unsuitable ({r['quality_note']}) - please recapture."}[r["triage"]]
    st.markdown(f"## :{col}[{r['triage']}] - {msg}")
    a, b, c = st.columns(3)
    a.image(r["raw"], caption="Preprocessed fundus", use_container_width=True)
    b.image(r["overlay"], caption="Grad-CAM: where the model looked", use_container_width=True)
    lo, hi = r["set"]
    c.metric("Predicted grade", f"{r['grade']} - {GRADES[r['grade']]}")
    c.metric(f"Conformal grade range ({1-P.cal['alpha']:.0%} coverage)", f"{lo}" if lo == hi else f"{lo}-{hi}")
    c.metric("Reliability score (P grade is correct)", f"{r['reliability']:.2f}")
    d, e = st.columns(2)
    d.subheader("Class probabilities (ensemble)"); d.bar_chart(pd.DataFrame({"p": r["probs"]}, index=GRADES))
    e.subheader("Reliability evidence")
    e.table(pd.DataFrame({"signal": ["image quality", "model disagreement (MI)", "predictive entropy", "Grad-CAM inside retina"],
                          "value": [f"{r['quality']:.2f} ({r['quality_note']})", f"{r['disagreement']:.3f}", f"{r['entropy']:.3f}", f"{r['cam_in_fov']:.2f}"]}))
    st.subheader("Per-backbone votes")
    st.table(pd.DataFrame({"backbone": r["names"], "grade": [int(m.argmax()) for m in r["member"]], "confidence": [f"{m.max():.2f}" for m in r["member"]]}))
else:
    st.info("Upload a fundus photo to begin. Evaluation plots: see artifacts/evaluation.png")
    for n in ["evaluation.png", "gradcam_gallery.png"]:
        p = os.path.join(art, n)
        if os.path.exists(p): st.image(p, caption=n)
