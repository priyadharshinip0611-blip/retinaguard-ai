"""RetinaGuard AI - Streamlit demo.   Run:  ARTIFACTS=artifacts streamlit run app.py"""
import os, io, json, numpy as np, cv2, streamlit as st, pandas as pd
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
COL = {"ACCEPT": "green", "REFER": "orange", "RETAKE": "red"}
rng_txt = lambda r: f"{r['set'][0]}" if r["set"][0] == r["set"][1] else f"{r['set'][0]}-{r['set'][1]}"


def msg(r):
    return {"ACCEPT": "Reliable enough to auto-grade.", "REFER": "Uncertain - send to an ophthalmologist.",
            "RETAKE": f"Image unsuitable ({r['quality_note']}) - please recapture."}[r["triage"]]


def referable(r): return float(r["probs"][2:].sum())


def show(r, key=""):
    st.markdown(f"## :{COL[r['triage']]}[{r['triage']}] - {msg(r)}")
    a, b, c = st.columns(3)
    a.image(r["raw"], caption="Preprocessed fundus", use_container_width=True)
    b.image(r["overlay"], caption="Grad-CAM: where the model looked", use_container_width=True)
    c.metric("Predicted grade", f"{r['grade']} - {GRADES[r['grade']]}")
    c.metric(f"Conformal grade range ({1-P.cal['alpha']:.0%} coverage)", rng_txt(r))
    c.metric("Reliability score (P grade is correct)", f"{r['reliability']:.2f}")
    c.metric("Referable DR probability (grade >= 2)", f"{referable(r):.0%}")
    d, e = st.columns(2)
    d.subheader("Class probabilities (ensemble)"); d.bar_chart(pd.DataFrame({"p": r["probs"]}, index=GRADES))
    e.subheader("Reliability evidence")
    e.table(pd.DataFrame({"signal": ["image quality", "model disagreement (MI)", "predictive entropy", "Grad-CAM inside retina"],
                          "value": [f"{r['quality']:.2f} ({r['quality_note']})", f"{r['disagreement']:.3f}", f"{r['entropy']:.3f}", f"{r['cam_in_fov']:.2f}"]}))
    st.subheader("Per-backbone votes")
    st.table(pd.DataFrame({"backbone": r["names"], "grade": [int(m.argmax()) for m in r["member"]], "confidence": [f"{m.max():.2f}" for m in r["member"]]}))


def readimg(f): return np.array(Image.open(f).convert("RGB"))


t1, t2, t3, t4 = st.tabs(["Single case", "Batch screening", "Robustness lab", "Model performance"])

with t1:
    f = st.file_uploader("Upload a retinal fundus image", type=["png", "jpg", "jpeg", "tif"], key="one")
    if f: show(P.predict(readimg(f)))
    else: st.info("Upload a fundus photo to begin.")

with t2:
    fs = st.file_uploader("Upload several fundus images (a screening camp batch)", type=["png", "jpg", "jpeg", "tif"], accept_multiple_files=True, key="many")
    if fs:
        rows = []; bar = st.progress(0.0)
        for i, f in enumerate(fs):
            r = P.predict(readimg(f)); rows.append({"file": f.name, "triage": r["triage"], "grade": r["grade"], "grade_name": GRADES[r["grade"]],
                                                     "grade_range": rng_txt(r), "referable_prob": round(referable(r), 3), "reliability": round(r["reliability"], 3),
                                                     "quality": round(r["quality"], 3), "note": r["quality_note"]}); bar.progress((i + 1) / len(fs))
        df = pd.DataFrame(rows); c1, c2, c3 = st.columns(3)
        for c, k in zip((c1, c2, c3), ("ACCEPT", "REFER", "RETAKE")): c.metric(k, int((df.triage == k).sum()))
        st.dataframe(df, use_container_width=True); st.download_button("Download screening report (CSV)", df.to_csv(index=False), "retinaguard_report.csv", "text/csv")
        st.caption("Workload view: only REFER cases need an ophthalmologist; RETAKE cases need a new photo.")

with t3:
    st.write("Degrade an image live and watch the safety layer react - the quality gate and reliability score should drop and triage should change.")
    f = st.file_uploader("Image", type=["png", "jpg", "jpeg", "tif"], key="lab")
    if f:
        base = readimg(f); c1, c2, c3 = st.columns(3)
        blur = c1.slider("Blur (sigma)", 0.0, 8.0, 0.0, 0.5); bright = c2.slider("Brightness x", 0.2, 2.5, 1.0, 0.1); noise = c3.slider("Noise (std)", 0, 60, 0, 5)
        x = base.copy()
        if blur > 0: x = cv2.GaussianBlur(x, (0, 0), blur)
        x = np.clip(x.astype(np.float32) * bright + np.random.default_rng(0).normal(0, noise, x.shape), 0, 255).astype(np.uint8)
        show(P.predict(x))

with t4:
    p = os.path.join(art, "results.json")
    if not os.path.exists(p): st.info("Run evaluation to populate this tab.")
    else:
        R = json.load(open(p)); sets = [k for k in R if k == "test" or k.startswith("ext_")]
        keys = ["n", "accuracy", "within_1", "macro_f1", "qwk", "referable_sens", "referable_spec", "ece", "conformal_coverage", "conformal_mean_width",
                "pct_accept", "pct_refer", "pct_retake", "accuracy_on_accepted", "error_detection_auroc", "baseline_maxprob_auroc"]
        st.dataframe(pd.DataFrame({k: {m: R[k].get(m) for m in keys} for k in sets}), use_container_width=True)
        st.write("**Per-backbone accuracy (test)**", R["test"]["per_backbone_accuracy"])
        if "ablation" in R: st.write("**Ablation - AURC (lower is better)**"); st.dataframe(pd.DataFrame(R["ablation"]).T, use_container_width=True)
        for n in ["evaluation.png", "gradcam_gallery.png"]:
            if os.path.exists(os.path.join(art, n)): st.image(os.path.join(art, n), caption=n)
