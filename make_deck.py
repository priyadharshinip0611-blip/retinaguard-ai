"""Build the pitch deck. Real numbers/plots are pulled from artifacts/results.json if present.
Usage: python make_deck.py [artifacts_dir] [out.pptx]"""
import json, sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

art = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts"); out = sys.argv[2] if len(sys.argv) > 2 else "docs/RetinaGuard_pitch.pptx"
res = json.load(open(art / "results.json")) if (art / "results.json").exists() else None
NAVY, TEAL, GREY = RGBColor(0x0B, 0x25, 0x45), RGBColor(0x13, 0x8D, 0x90), RGBColor(0x55, 0x5B, 0x66)
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)

def slide(title, bullets=None, size=20, notes=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.1)); bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    t = s.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(12), Inches(0.8)).text_frame; t.text = title
    t.paragraphs[0].font.size = Pt(32); t.paragraphs[0].font.bold = True; t.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
    if bullets:
        tf = s.shapes.add_textbox(Inches(0.7), Inches(1.5), Inches(11.9), Inches(5.4)).text_frame; tf.word_wrap = True
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.text = "•  " + b; p.font.size = Pt(size); p.font.color.rgb = GREY; p.space_after = Pt(10)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s

slide("RetinaGuard AI", ["Reliability-aware diabetic retinopathy grading", "A screening aid that knows when NOT to trust itself",
      "Final-year project  ·  Data Science / Deep Learning / Medical Imaging"], 26)
slide("The problem", ["537 M adults live with diabetes; DR is a leading cause of preventable blindness",
      "Screening needs specialists; manual grading is slow and inconsistent",
      "Published CNNs report 90-97% accuracy - but on one dataset, with random splits",
      "In the clinic: different cameras, blurry/dark photos, borderline grades -> silent, confident mistakes",
      "The real gap is not accuracy, it is KNOWING WHEN THE MODEL IS WRONG"])
slide("What existing work does (and misses)", [
      "Accuracy-chasing comparisons [Mustaqim; Al-ahmadi]: no uncertainty, no explainability, one dataset",
      "Uncertainty with rejection [Ramalingam]: fixed 0.7 threshold, refuses 25% of cases, no explanation",
      "Evidential / quality filters [El Bellaj; Akram]: quality only prunes training data; pooled-data testing",
      "Quality + Grad-CAM [Abirami; DRetNet]: single backbone, quality treated as a class or enhanced away",
      "Nobody gives a statistical guarantee on the grade, or a unified reliability signal tested across datasets"], 19)
slide("Our idea: one reliability layer around the grader", [
      "1  Quality gate - trained on synthetic degradations, no labelled bad images needed",
      "2  Multi-backbone ensemble (ResNet50, DenseNet121, EfficientNet-B0, MobileNetV3) + temperature scaling",
      "3  Ordinal conformal prediction - 'Grade 2-3' with a 90% coverage guarantee",
      "4  Grad-CAM + focus check - is the explanation inside the retina and concentrated?",
      "5  Learned reliability score = P(grade correct) from 6 signals; threshold tuned to a target accuracy",
      "6  Triage: ACCEPT  /  REFER to clinician  /  RETAKE image"], 20)
slide("Novelty (what we claim, honestly)", [
      "Each piece exists alone; the contribution is the integrated, evaluated reliability layer",
      "NEW vs survey: conformal ordinal grade ranges with finite-sample coverage",
      "NEW: single learned reliability score replacing fixed thresholds; adaptive to a target accuracy",
      "NEW: label-free quality model from synthetic degradations; quality feeds the decision, not just a filter",
      "NEW: Grad-CAM focus used as a reliability feature, not just a picture",
      "Evaluation: train on APTOS, test on unseen IDRiD - does reliability detect the shift?"], 19)
slide("System architecture", ["Upload -> crop + Ben-Graham enhancement -> quality score",
      "-> 4 backbones (flip TTA) -> temperature-scaled probabilities -> ensemble mean / entropy / disagreement",
      "-> conformal grade range  +  Grad-CAM focus  -> reliability meta-model -> triage decision",
      "Streamlit app shows grade, range, heatmap, per-model votes, and the reason for the decision"])
if res:
    t = res["test"]; e = res.get("external")
    rows = [f"Internal test (APTOS held-out, n={t['n']}): acc {t['accuracy']:.1%}, QWK {t['qwk']:.3f}, referable sens {t['referable_sens']:.1%}"]
    if t.get("accuracy_on_accepted") is not None: rows.append(f"Auto-graded {t['pct_accept']:.0%} of cases at {t['accuracy_on_accepted']:.1%} accuracy (within-1-grade {t['within1_on_accepted']:.1%})")
    rows.append(f"Conformal coverage {t['conformal_coverage']:.1%} (target {1-res['alpha']:.0%}), mean range width {t['conformal_mean_width']:.2f} grades")
    if e: rows.append(f"External (n={e['n']}): acc {e['accuracy']:.1%}, QWK {e['qwk']:.3f}; refer+retake rises to {e['pct_refer']+e['pct_retake']:.0%}")
    s = slide("Results", rows, 16, "Numbers pulled automatically from results.json")
    if (art / "evaluation.png").exists(): s.shapes.add_picture(str(art / "evaluation.png"), Inches(0.6), Inches(3.9), width=Inches(12.1))
else:
    slide("Results", ["Run training + evaluation, then re-run make_deck.py to auto-fill this slide.", "Plots: risk-coverage, reliability histograms, confusion matrix, Grad-CAM gallery"])
slide("Evaluation plan", ["Datasets: APTOS 2019 (train/val/cal/test) -> IDRiD (external, never seen)", "Metrics: accuracy, macro-F1, QWK, referable sensitivity/specificity, ECE",
      "Reliability: risk-coverage / AURC vs max-probability baseline, error-detection AUROC, conformal coverage + width",
      "Ablations: remove quality / disagreement / CAM-focus / conformal; single backbone vs ensemble",
      "Robustness: accuracy and triage rate vs injected blur / darkness"])
slide("Impact, limits, next steps", ["Impact: safer triage for low-resource screening; fewer silent errors; interpretable output",
      "Limits: public datasets only; grade noise; Grad-CAM is coarse; not clinically validated; NOT a medical device",
      "Next: EyePACS/Messidor external tests, lesion segmentation (IDRiD masks), DME, mobile deployment, prospective study"])
slide("Thank you  -  Questions", ["Code, app and reproducible evaluation included", "Demo: streamlit run app.py"], 26)
Path(out).parent.mkdir(exist_ok=True, parents=True); prs.save(out); print("saved", out)
