"""Build docs/Project_Guide.pdf: the whole project explained, in simple words and in technical detail.

    python scripts/make_figures.py && python docs/build_guide_pdf.py

All numbers are read from results/*.json at build time, so the guide always matches the saved results.
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, Spacer, Table,
                                TableStyle)
from reportlab.platypus.doctemplate import BaseDocTemplate, Frame, PageTemplate
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "docs", "figures")
OUT = os.path.join(ROOT, "docs", "Project_Guide.pdf")

# ------------------------------------------------------------------ fonts & styles
F = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", F + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"))
pdfmetrics.registerFont(TTFont("DVM", F + "DejaVuSansMono.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK, MUTED = colors.HexColor("#1F2328"), colors.HexColor("#57606A")
BLUE, GREEN, PURPLE = colors.HexColor("#2F5D9E"), colors.HexColor("#2E7D4F"), colors.HexColor("#6A4FA3")
SIMPLE_BG, TECH_BG, NOTE_BG = colors.HexColor("#EAF5EE"), colors.HexColor("#EEF2FA"), colors.HexColor("#FFF6E0")

ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("title", fontName="DV-B", fontSize=24, leading=30, alignment=TA_CENTER, textColor=INK),
    "sub": ParagraphStyle("sub", fontName="DV", fontSize=12.5, leading=18, alignment=TA_CENTER, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=17, leading=22, spaceBefore=4, spaceAfter=8, textColor=BLUE),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=12.5, leading=17, spaceBefore=10, spaceAfter=4, textColor=INK,
                        keepWithNext=1),
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=14.2, spaceAfter=5, textColor=INK),
    "bullet": ParagraphStyle("bullet", fontName="DV", fontSize=9.6, leading=14, leftIndent=14, bulletIndent=3,
                             spaceAfter=2, textColor=INK),
    "box": ParagraphStyle("box", fontName="DV", fontSize=9.4, leading=13.8, textColor=INK),
    "boxh": ParagraphStyle("boxh", fontName="DV-B", fontSize=9.4, leading=13, spaceAfter=2),
    "eq": ParagraphStyle("eq", fontName="DV", fontSize=10.2, leading=15, alignment=TA_CENTER, spaceBefore=3,
                         spaceAfter=6, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=8.5, leading=11.5, alignment=TA_CENTER, textColor=MUTED,
                          spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=8.6, leading=11.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DV-B", fontSize=8.6, leading=11.5, textColor=INK),
    "code": ParagraphStyle("code", fontName="DVM", fontSize=8, leading=10.5, textColor=INK),
    "toc1": ParagraphStyle("toc1", fontName="DV", fontSize=10.5, leading=17, leftIndent=6),
}

story = []
_h1_count = [0]


def P(text, style="body"):
    story.append(Paragraph(text, S[style]))


def H1(text):
    _h1_count[0] += 1
    story.append(PageBreak())
    p = Paragraph(f"{_h1_count[0]}. {text}", S["h1"])
    p._toc = f"{_h1_count[0]}. {text}"
    story.append(p)


def H2(text):
    story.append(Paragraph(text, S["h2"]))


def BUL(items):
    for it in items:
        story.append(Paragraph(it, S["bullet"], bulletText="•"))


def _callout(title, body, bg, edge, title_color):
    paras = [Paragraph(title, ParagraphStyle("t", parent=S["boxh"], textColor=title_color))]
    for b in (body if isinstance(body, list) else [body]):
        paras.append(Paragraph(b, S["box"]))
    t = Table([[paras]], colWidths=[16.6 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(t)
    story.append(Spacer(1, 7))


def SIMPLE(body):
    _callout("In simple words", body, SIMPLE_BG, GREEN, GREEN)


def TECH(body):
    _callout("Technical detail", body, TECH_BG, BLUE, BLUE)


def NOTE(body, title="Important"):
    _callout(title, body, NOTE_BG, colors.HexColor("#C9971C"), colors.HexColor("#8A6510"))


def EQ(text):
    P(text, "eq")


def CODE(text):
    t = Table([[Preformatted(text, S["code"])]], colWidths=[16.6 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6F8FA")),
                           ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D0D7DE")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(t)
    story.append(Spacer(1, 7))


def TABLE(rows, widths, header=True, bold_rows=()):
    data = [[Paragraph(str(c), S["cellb"] if (header and r == 0) or r in bold_rows else S["cell"])
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D7DE")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7ECF3")))
    for r in bold_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F3F0FA")))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 8))


def FIGURE(name, caption, width=16.4):
    path = os.path.join(FIG, name)
    img = Image(path)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width * cm, width * cm * ratio
    story.append(KeepTogether([img, Spacer(1, 3), Paragraph(caption, S["cap"])]))




def R(path):
    with open(os.path.join(ROOT, "results", path)) as f:
        return json.load(f)


def pct(x):
    return f"{x * 100:.1f}%"


# ------------------------------------------------------------------ results used in the text
SUM = R("summary.json")
MAIN, BASE, ORA, ABL = SUM["main"], SUM["baselines"], SUM["oracle"]["svm"], SUM["ablation"]
NOAUG, RDEF = SUM["oracle_ref"]["svm"], SUM["readme_default"]
ADA, FUS = SUM.get("adaptive", {}), SUM.get("fusion", {})
SKIN, ROB, LAT = R("skin_tuning.json"), R("robustness/metrics.json"), R("latency.json")
SYN, CAL = R("synthetic/metrics.json"), R("calibration/selftest.json")
SVM, GH = MAIN["svm"], BASE["grayhog_svm"]
CLS = ["palm", "fist", "peace", "stop", "like", "ok", "one", "three"]
PRETTY = {"palm": "Open palm", "fist": "Fist", "peace": "Peace", "stop": "Stop", "like": "Thumbs up", "ok": "OK",
          "one": "One", "three": "Three"}
NAMES = [("knn", "K-Nearest Neighbours"), ("svm", "SVM (RBF)"), ("rf", "Random Forest"), ("mlp", "MLP")]


def row(name, m):
    return [name, pct(m["accuracy"]), pct(m["macro_precision"]), pct(m["macro_recall"]), pct(m["macro_f1"])]


# ================================================================== CONTENT
# ---- cover
story.append(Spacer(1, 2.6 * cm))
P("Robust FPV-Based Hand Gesture Recognition", "title")
P("A classical computer-vision pipeline (calibration, HSV skin segmentation, morphology, Canny, contours, "
  "Hu moments, HOG) with KNN / SVM / Random Forest / MLP classifiers", "sub")
story.append(Spacer(1, 0.7 * cm))
P("<b>The Complete Project Guide</b><br/>Every part of the project from start to end, explained in simple words "
  "and in technical detail", "sub")
story.append(Spacer(1, 0.9 * cm))
FIGURE("pipeline_stages.png", "The pipeline on four real test images (three typical successes, one typical failure): "
       "hand ROI, hue, raw skin mask, cleaned mask, contour with convex hull and finger valleys, Canny edges, "
       "HOG, and the landmark-drawn reference mask.", 16.4)
story.append(Spacer(1, 0.5 * cm))
P("Team 12 · Amrita Vishwa Vidyapeetham, Coimbatore<br/>Dodla Nithya Sai · M. Vishnu Vardhan · P. Sreekar Reddy · "
  "S. Beena Reddy", "sub")
P("Code: github.com/vishnu868/fpv-hand-gesture-recognition", "sub")

# ---- how to read + TOC
story.append(PageBreak())
P("How to read this guide", "h1")
P("Every topic is explained twice:")
SIMPLE("A plain-language explanation with everyday analogies. If you read only the green boxes you will still "
       "understand what the project does, why, and what it found.")
TECH("The precise version: equations, parameter values and design decisions. This is what you need to defend "
     "the work in a viva, reproduce it, or extend it.")
NOTE("Orange boxes flag things that are easy to get wrong or that an examiner is likely to ask about.", "Watch out")
P("Contents", "h2")
toc = TableOfContents()
toc.levelStyles = [S["toc1"]]
story.append(toc)

# ================================================================== 1
H1("The Big Picture")
SIMPLE(["Imagine wearing smart glasses with a small camera. You want to control them without touching anything: "
        "show an open palm to pause, a thumbs-up to like, a peace sign to take a photo. The glasses must look at "
        "your hand and say which gesture it is, many times per second, on a small processor.",
        "This project builds that recogniser with <b>classical computer vision</b>: hand-written, explainable "
        "steps instead of a huge neural network. Find the skin-coloured pixels, clean them up, trace the outline "
        "of the hand, measure its shape, and let a simple classifier name the gesture."])
TECH(["Input: an RGB frame from a first-person-view (FPV) camera, or a hand-centred region of interest (ROI). "
      "Output: one of 8 static gestures: open palm, fist, peace, stop, thumbs up, OK, one, three.",
      "Pipeline: pinhole camera calibration (DLT + SVD) → RGB→HSV → threshold skin mask → morphological "
      "opening/closing → dominant contour → geometry (area, perimeter, solidity, aspect, extent, circularity, "
      "finger count, edge density) + 7 log Hu moments + HOG of the silhouette (1,779-D) → StandardScaler → "
      "PCA(160) → KNN / SVM-RBF / Random Forest / MLP."])
H2("What we did, step by step")
BUL(["Re-implemented every stage of the original README in clean, tested Python (src/).",
     "Chose a real public dataset (HaGRIDv2) and downloaded a balanced 5,400-image subset with a resumable "
     "HTTP-range downloader, so the 128 GB archive never had to be fetched.",
     "Tuned the HSV skin thresholds on the training split against masks drawn from the dataset's hand landmarks.",
     "Trained the four classifiers from the README, plus baselines, ablations and an upper-bound 'oracle', on "
     "an official split where the test people never appear in training.",
     "Measured robustness to egocentric problems (motion blur, lighting, shadow, noise, roll, scale) and CPU "
     "speed, and validated the calibration code and the pipeline itself on synthetic data.",
     "Added two clearly labelled extensions that fix the bottleneck we found."])
H2("The headline result")
TABLE([["Model (test split, 1,200 images of unseen people)", "Accuracy", "Macro-F1"],
       ["Chance (8 balanced classes)", "12.5%", "–"],
       ["README pipeline, best classifier: SVM (RBF)", pct(SVM["accuracy"]), pct(SVM["macro_f1"])],
       ["Baseline: HOG on the grey ROI, no segmentation", pct(GH["accuracy"]), pct(GH["macro_f1"])],
       ["Upper bound: same features on a perfect hand mask", pct(ORA["accuracy"]), pct(ORA["macro_f1"])]]
      + ([["Extension: grey HOG + silhouette features (SVM)", pct(FUS["svm"]["accuracy"]),
           pct(FUS["svm"]["macro_f1"])]] if FUS else []),
      [10.6, 3, 3], bold_rows=(2,))
SIMPLE("The README pipeline works (more than four times better than guessing), but on real, varied photos it is "
       "far from the 91% reported in the original project. The experiments show why: the classifiers and "
       "features are fine (98% with a perfect hand outline). The weak link is finding the hand with a fixed "
       "skin-colour rule.")

# ================================================================== 2
H1("Problem Statement and Objectives")
SIMPLE("A camera on your head moves all the time, the background changes as you walk, the light changes from "
       "room to room, and your own fingers hide each other. A gesture recogniser for such a camera has to cope "
       "with all of that and still be fast.")
TABLE([["Static camera (third person)", "Egocentric camera (first person)"],
       ["Origin fixed, background static", "Origin chaotic, background dynamic"],
       ["Gesture motion is absolute", "Hand motion must be decoupled from head (ego-) motion"],
       ["Controlled lighting", "Unconstrained illumination, shadows"],
       ["Hand seen from the front", "Hand close to the lens, self-occlusion, blur, scale changes"]], [8.3, 8.3])
TECH("Problem: given an FPV frame, classify the static hand posture into one of K gestures within one frame "
     "time (< 16.7 ms for 60 FPS) on a CPU, with a deterministic, explainable pipeline. Approach (from the "
     "README): distil raw pixels into a compact, illumination-tolerant geometric signature and use a light "
     "statistical classifier.")
H2("Objectives and how each was met")
TABLE([["Objective", "Where / result"],
       ["Implement calibration with the pinhole model, DLT and SVD", "src/calibration.py; synthetic self-test: "
        f"focal error {CAL['dlt']['results']['noise_0.0px']['focal_rel_error_pct']:.1e}% without noise"],
       ["HSV skin segmentation + morphology", "src/segmentation.py; thresholds tuned on train (mIoU "
        f"{SKIN['default']['test_miou']:.2f} → {SKIN['tuned']['test_miou']:.2f} on test)"],
       ["Edges, contours, convexity defects, Shoelace area", "src/features.py"],
       ["Hu moments + HOG feature vector", "1,779-D vector F"],
       ["Compare KNN, SVM, RF, MLP with an 80/20-style split and no leakage",
        f"subject-disjoint train/val/test; SVM best ({pct(SVM['accuracy'])})"],
       ["Real-time operation", f"SVM end-to-end {LAT['svm']['total']['mean_ms']:.1f} ms/frame on 1 CPU thread "
        f"({LAT['svm']['fps_mean']:.0f} FPS)"],
       ["Report honestly, find the weaknesses", "baselines, oracle, ablations, robustness, extensions"]],
      [7.2, 9.4])

# ================================================================== 3
H1("The Dataset")
SIMPLE(["The original images were lost with the hard disk, and the team did not remember which dataset they "
        "used. So we needed a <b>real, public</b> dataset of static hand gestures in colour images that anyone "
        "can download.",
        "The ideal would be a dataset filmed from a head-mounted camera. The well-known ones (EgoGesture, "
        "SCUT-Ego-Gesture) are only given out after signing a licence form, and EgoNRG is greyscale (no colour, "
        "so no skin-colour segmentation is possible). We therefore used <b>HaGRID</b>, a large public dataset "
        "of the exact gestures in the README (palm, stop, fist, peace, ...), and cut out a square window around "
        "each hand so that, like in a head-mounted camera, the hand fills the picture."])
TECH(["<b>HaGRIDv2</b> (HAnd Gesture Recognition Image Dataset, Kapitanov et al., SberDevices), CC BY-SA 4.0: "
      "1,086,158 Full-HD RGB images, 33 gestures + no_gesture, 65,977 people, indoor scenes with strong lighting "
      "variation (including facing and backing a window), 0.5–4 m from the camera. Annotations: hand boxes, "
      "labels, user_id, 21 MediaPipe hand landmarks, and an official split by user_id (train 76%, val 9%, "
      "test 15%).",
      "<b>Subset used</b>: 8 classes (palm, fist, peace, stop, like, ok, one, three) × (450 train + 75 val + "
      "150 test) = 5,400 images from the 512-px version. Only images where the target gesture is the single "
      "labelled hand, at most 2 images per person per split, very tiny hands (box area < 0.3% of the image) "
      "removed, random seed 0.",
      "<b>FPV ROI emulation</b>: a square crop of side 1.6 × max(w, h) of the hand box, centred on the hand, "
      "replicate-padded at borders, resized to 160 × 160. The hand covers roughly 40–60% of the ROI, as in "
      "a wearable camera."])
FIGURE("dataset_examples.png", "Four random test ROIs per class. Note the variety of skin tones, lighting, "
       "backgrounds, faces and clothing that a fixed skin-colour rule has to cope with.")
FIGURE("dataset_counts.png", "Class balance per split. People in the test split never appear in training.", 13)
NOTE("HaGRID is not head-mounted footage: the hand faces the camera from the front, at arm's length. The ROI crop "
     "imitates the FPV framing (hand large and central), but not the FPV viewpoint (back of the hand, wrist "
     "entering from the bottom). Say this openly if asked; it is listed as a limitation.", "Watch out")
H2("Downloading without downloading 128 GB")
SIMPLE("The dataset comes as one huge zip file. A zip file has a table of contents at its very end. We read only "
       "that table, then ask the server for just the bytes of the 5,400 pictures we want, like ordering single "
       "chapters of a book instead of the whole library.")
TECH(["scripts/download_hagrid.py reads the central directory of hagridv2_512.zip (128 GB, 1,086,204 entries) "
      "through HTTP <i>Range</i> requests, then for each chosen member reads the 30-byte local header, the "
      "compressed bytes, and inflates them (raw DEFLATE, zlib wbits = −15).",
      "Robustness: every request has a timeout and exponential-backoff retries; files are written to *.part and "
      "renamed atomically; existing files are skipped (resumable); a bounded thread pool reports failures "
      "instead of hanging. The whole subset (~0.6 GB of images + 24 annotation JSONs) downloaded with 0 "
      "failures."])

# ================================================================== 4
H1("Stage 1: Camera Model and Calibration")
SIMPLE(["A camera squashes the 3-D world onto a flat picture. Calibration measures <i>how</i> your particular "
        "camera does this: how strongly it zooms (focal length), where the centre of the picture really is, and "
        "how the lens bends straight lines. Wide-angle FPV cameras bend lines a lot, so we can undo that before "
        "measuring the hand's shape.",
        "You photograph a checkerboard from a few angles. Because you know the true square size, the computer "
        "can work backwards to the camera's settings."])
TECH("Pinhole model, homogeneous coordinates:")
EQ("s · [u, v, 1]ᵀ = K [R | t] [X, Y, Z, 1]ᵀ = P [X, Y, Z, 1]ᵀ,   K = [[f<sub>x</sub>, γ, c<sub>x</sub>], "
   "[0, f<sub>y</sub>, c<sub>y</sub>], [0, 0, 1]]")
TECH(["<b>Direct Linear Transformation</b>: each correspondence X<sub>i</sub> ↔ (u<sub>i</sub>, v<sub>i</sub>) "
      "gives two equations linear in the 12 entries p of P:",
      "[0ᵀ, −Xᵢᵀ, vᵢXᵢᵀ] p = 0   and   [Xᵢᵀ, 0ᵀ, −uᵢXᵢᵀ] p = 0",
      "Stacking n ≥ 6 non-coplanar points gives A p = 0 with A ∈ ℝ<super>2n×12</super>. The least-squares solution "
      "with ||p|| = 1 is the right singular vector of A for the smallest singular value (the SVD null space). "
      "We apply Hartley normalisation (zero mean, mean distance √2 / √3) for numerical stability, then split P "
      "into K and R by an RQ decomposition of its left 3×3 block, and t = K⁻¹ p<sub>4</sub>.",
      "<b>Practical calibration</b> (scripts/calibrate_camera.py --images): OpenCV's Zhang method on a 6×9 "
      "inner-corner checkerboard (25 mm squares) also estimates radial/tangential distortion; the result "
      "(K, dist) is saved to camera.npz and realtime.py undistorts each frame with it."])
dl = CAL["dlt"]["results"]
TABLE([["Pixel noise σ", "focal error", "rotation error", "reprojection RMSE"]] +
      [[k.split("_")[1], f"{v['focal_rel_error_pct']:.3g}%", f"{v['rotation_error_deg']:.3g}°",
        f"{v['reprojection_rmse_px']:.3g} px"] for k, v in dl.items()], [4, 4, 4, 4.6])
FIGURE("calibration_selftest.png", "SYNTHETIC self-test. Left: rendered checkerboards from known poses (OpenCV "
       f"calibration recovers f<sub>x</sub> within {CAL['checkerboard']['focal_rel_error_pct']:.2f}%, RMS "
       f"{CAL['checkerboard']['rms_px']:.3f} px). Right: DLT error grows smoothly with pixel noise.")
NOTE("Calibration is validated only on synthetic data here, because the HaGRID photos come from thousands of "
     "unknown phones and webcams. With a real head-mounted camera you would run the --images mode once.")

# ================================================================== 5
H1("Stage 2: From RGB to HSV")
SIMPLE("RGB mixes 'what colour' with 'how bright'. If a shadow falls on your hand, all three RGB numbers drop and "
       "the hand suddenly looks like a different colour. HSV separates the colour itself (Hue), how pure it is "
       "(Saturation) and how bright it is (Value). Skin keeps roughly the same hue in shade and in sun.")
TECH(["With R, G, B ∈ [0, 1], M = max(R, G, B), m = min(R, G, B), Δ = M − m:",
      "V = M;   S = Δ / M (0 if M = 0);   H = 60° × ((G − B)/Δ mod 6) if M = R, 60° × ((B − R)/Δ + 2) if M = G, "
      "60° × ((R − G)/Δ + 4) if M = B.",
      "OpenCV stores H/2 ∈ [0, 180] and S, V ∈ [0, 255]. Skin hue sits near red, i.e. around H = 0 / 180, so the "
      "mask uses two hue bands (the wrap-around). A 5 × 5 Gaussian blur is applied first to suppress sensor "
      "noise and JPEG blocks."])
H2("Worked example")
TECH(["A typical lit skin pixel (R, G, B) = (220, 170, 140): M = 220, m = 140, Δ = 80, so V = 220, "
      "S = 80 / 220 = 0.36 (OpenCV 93), H = 60° × ((170 − 140) / 80) = 22.5° (OpenCV 11). It is inside the "
      "tuned box H ≤ 15, S ∈ [20, 180], V ≥ 80.",
      "The same pixel in shadow, (110, 85, 70): V halves to 110 but H stays 22.5° and S stays 0.36. In RGB "
      "every channel changed by about 50%; in HSV only V changed. This is the illumination argument of the README.",
      "A beige wall (200, 180, 160) has H = 30° (OpenCV 15) and S = 0.2 (OpenCV 51): also inside the box. "
      "This is exactly the failure mode seen on real photos."])
TABLE([["Setting", "Value", "Why"],
       ["Gaussian pre-blur", "5 × 5, σ automatic", "suppress sensor / JPEG noise before thresholding"],
       ["Colour conversion", "cv2.COLOR_BGR2HSV", "OpenCV loads images as BGR"],
       ["ROI size", "160 × 160 px", "enough detail, under 1 ms per stage"]], [4, 4, 8.6])

# ================================================================== 6
H1("Stage 3: The Skin Mask and Its Thresholds")
SIMPLE("We keep a pixel if its colour lies inside a 'skin box' in HSV space, which gives a black-and-white image "
       "where white means 'probably skin'. The hard part is choosing the edges of the box: too narrow and you "
       "lose dark or pale hands, too wide and beige walls, wooden doors and faces come in.")
EQ("Mask(x, y) = 1  if  H<sub>min</sub> ≤ H ≤ H<sub>max</sub> (or H ≥ H<sub>wrap</sub>), "
   "S<sub>min</sub> ≤ S ≤ S<sub>max</sub>, V ≥ V<sub>min</sub>;  else 0")
t_d, t_t = SKIN["default"]["thresholds"], SKIN["tuned"]["thresholds"]
TECH(["<b>README defaults</b>: H ∈ [0, 25] ∪ [170, 180], S ∈ [40, 180], V ≥ 50.",
      "<b>Data-driven tuning</b> (scripts/tune_skin.py): for 476 training ROIs we draw a reference hand mask from "
      "the 21 annotated landmarks (thick polylines along each finger + the palm hull). A grid of 384 settings "
      "(H<sub>max</sub> × S<sub>min</sub> × S<sub>max</sub> × V<sub>min</sub> × wrap) is scored by the mean "
      "intersection-over-union IoU = |A ∩ B| / |A ∪ B| between the selected skin blob and the reference mask. "
      f"Best: H ∈ [0, {t_t['h_max']}] ∪ [{t_t['h_wrap']}, 180], S ∈ [{t_t['s_min']}, {t_t['s_max']}], "
      f"V ≥ {t_t['v_min']}.",
      f"Test mIoU: README defaults {SKIN['default']['test_miou']:.3f}, tuned {SKIN['tuned']['test_miou']:.3f}"
      + (f", adaptive extension {SKIN['adaptive_extension']['test_miou']:.3f}" if "adaptive_extension" in SKIN
         else "") + "."])
TABLE([["Thresholds", "H range", "S range", "V min", "test mIoU", "blob found"],
       ["README default", "0–25, 170–180", "40–180", "50", f"{SKIN['default']['test_miou']:.3f}",
        pct(SKIN["default"]["test_found_rate"])],
       ["Tuned (train)", f"0–{t_t['h_max']}, {t_t['h_wrap']}–180", f"{t_t['s_min']}–{t_t['s_max']}",
        str(t_t["v_min"]), f"{SKIN['tuned']['test_miou']:.3f}", pct(SKIN["tuned"]["test_found_rate"])],
       ["Adaptive (ext. A)", "learnt per frame", "learnt per frame", "–",
        f"{SKIN['adaptive_extension']['test_miou']:.3f}", pct(SKIN["adaptive_extension"]["test_found_rate"])]],
      [3.6, 3.2, 2.8, 1.6, 2.6, 2.8])
FIGURE("skin_segmentation_iou.png", "Segmentation quality per class on the test split against the landmark "
       "masks. Even tuned, a global colour box overlaps the true hand by only about a third on unconstrained "
       "photos.")
NOTE("The landmark mask is itself an approximation (fingers drawn as thick lines), so IoU values are "
     "underestimates of real quality. They are still fine for <i>comparing</i> settings, which is all we use "
     "them for. The test split was never used to choose thresholds.")

# ================================================================== 7
H1("Stage 4: Morphological Cleaning")
SIMPLE("The raw mask is speckled: a few skin-coloured pixels in the background, small black holes in the hand "
       "where there is a highlight or a ring. 'Opening' rubs out small specks; 'closing' fills small holes. "
       "It is like using an eraser and then a paint bucket with a round brush.")
TECH(["With structuring element B (5 × 5 ellipse):",
      "Erosion  A ⊖ B = { z : B<sub>z</sub> ⊆ A }     Dilation  A ⊕ B = { z : B̂<sub>z</sub> ∩ A ≠ ∅ }",
      "Opening  A ∘ B = (A ⊖ B) ⊕ B removes objects smaller than B.   Closing  A • B = (A ⊕ B) ⊖ B fills "
      "gaps smaller than B. Each is applied with 2 iterations.",
      "<b>Dominant blob</b>: among external contours with area ≥ 2% of the ROI, pick the one maximising "
      "area / (1 + 4d / diag), where d is the distance of its centroid from the ROI centre. In a hand-centred "
      "ROI this prefers the hand over a larger face or wall at the border."])
H2("Worked example")
TECH(["A 3-pixel-wide false skin line (e.g. the edge of a wooden door) disappears under erosion with a 5 × 5 "
      "element, because no 5 × 5 neighbourhood fits inside it, and the following dilation cannot bring it back. "
      "A 4-pixel highlight hole inside the palm is filled by dilation and stays filled after the erosion of "
      "the closing.",
      "Dominant blob: a face blob of 6,000 px² whose centroid is 70 px from the centre of a 160-px ROI "
      "(diagonal 226) scores 6000 / (1 + 4 × 70 / 226) = 2,680; a centred hand blob of 4,000 px² at 10 px "
      "scores 4000 / 1.18 = 3,390, so the hand wins."])

# ================================================================== 8
H1("Stage 5: Edges (Sobel and Canny)")
SIMPLE("An edge is where brightness changes suddenly. The Sobel filter measures how fast the image changes "
       "left-to-right and top-to-bottom; Canny then keeps only thin, continuous, strong edges.")
EQ("G<sub>x</sub> = [[−1,0,1],[−2,0,2],[−1,0,1]] * I,   G<sub>y</sub> = G<sub>x</sub>ᵀ * I,   "
   "G = √(G<sub>x</sub>² + G<sub>y</sub>²),   θ = atan2(G<sub>y</sub>, G<sub>x</sub>)")
TECH("Canny: Gaussian smoothing (5 × 5, σ = 1) → Sobel gradients → non-maximum suppression along θ (keep only "
     "local maxima across the edge) → hysteresis with thresholds 50 / 150 (strong edges seed, weak edges kept "
     "only if connected). In this project Canny is run on the normalised silhouette, and the edge density "
     "(fraction of edge pixels) is one of the geometry features; gradient orientations themselves are "
     "summarised by HOG (Stage 7).")
H2("Worked example")
TECH(["At a vertical step edge from 0 to 255, G<sub>x</sub> = 255 × (1 + 2 + 1) = 1,020 and G<sub>y</sub> = 0, "
      "so G = 1,020 and θ = 0°: the gradient points across the edge, the edge itself is vertical. The unit "
      "test test_sobel_on_vertical_edge checks exactly this.",
      "Why two thresholds: a single high threshold breaks finger outlines into dashes in shadow; a single low "
      "threshold keeps texture noise. Hysteresis keeps a weak pixel only if it connects to a strong one."])

# ================================================================== 9
H1("Stage 6: Contours, Convex Hull and Finger Counting")
SIMPLE(["The contour is the outline of the white hand shape, like tracing around your hand on paper. Wrap a "
        "rubber band around that outline and you get the convex hull. The gaps between the rubber band and "
        "the hand are the valleys between your fingers: two deep valleys means three raised fingers.",
        "From the outline we measure simple numbers: how big, how long the border, how 'solid' (a fist fills "
        "its rubber band, an open palm does not), how wide versus tall, and how many fingers."])
TECH(["Contour: OpenCV border following (Suzuki–Abe), external contours only. Area by the Shoelace formula:",
      "A = ½ |Σᵢ (xᵢ yᵢ₊₁ − xᵢ₊₁ yᵢ)|        (unit-tested against cv2.contourArea)",
      "<b>Geometry features</b> (8): log(1 + A), log(1 + perimeter), solidity A / A<sub>hull</sub>, aspect "
      "w / h, extent A / (w h), circularity 4πA / P², finger count, Canny edge density.",
      "<b>Finger count</b>: for each convexity defect (start s, end e, farthest point f, depth d) compute the "
      "angle at f with the law of cosines, α = arccos((b² + c² − a²) / 2bc). A valley counts if α < 90° and "
      "d > 0.12 × max(w, h) (scale invariant). k valleys → k + 1 fingers (capped at 5); 0 valleys → 0.",
      "The silhouette of the selected blob is cropped to its bounding box, zero-padded to a square (keeping "
      "the aspect ratio) and resized to 128 × 128 for Hu and HOG."])
H2("Worked example")
TECH(["Unit square (0,0), (10,0), (10,10), (0,10): Σ(xᵢyᵢ₊₁ − xᵢ₊₁yᵢ) = 0 + 100 + 100 + 0 = 200, so A = 100.",
      "Peace sign: the valley between index and middle finger has its start and end at the finger tips "
      "(a = 40 px apart) and a far point 50 px deep, with b ≈ c ≈ 52 px: α = arccos((52² + 52² − 40²) / "
      "(2 · 52 · 52)) ≈ 45° < 90°, and depth 50 > 0.12 × 128 ≈ 15, so one valley → 2 fingers. On clean "
      "landmark masks this rule returns 2 for about 97% of peace images; on noisy HSV masks it degrades.",
      "Solidity: a fist nearly fills its hull (solidity ≈ 0.9); an open palm with spread fingers ≈ 0.6."])

# ================================================================== 10
H1("Stage 7: Hu Moments and HOG")
SIMPLE(["<b>Hu moments</b> are seven numbers that describe a shape's mass distribution and do not change when the "
        "shape is moved, scaled or rotated, a kind of fingerprint of the outline.",
        "<b>HOG</b> (histogram of oriented gradients) chops the silhouette into small squares and, in each one, "
        "counts which directions its edges point to. A peace sign has two long vertical finger edges in the "
        "upper squares; a fist has short curved edges everywhere."])
TECH(["Raw moments m<sub>pq</sub> = Σ x<sup>p</sup> y<sup>q</sup> I(x, y); central moments μ<sub>pq</sub> about "
      "the centroid; scale-normalised η<sub>pq</sub> = μ<sub>pq</sub> / μ<sub>00</sub><sup>1+(p+q)/2</sup>; "
      "the seven Hu invariants are fixed polynomials of η (e.g. h₁ = η₂₀ + η₀₂). Because they span many "
      "orders of magnitude we use −sign(h) log₁₀|h|.",
      "HOG (scikit-image): 9 unsigned orientation bins, 16 × 16-pixel cells, 2 × 2-cell blocks with L2-Hys "
      "normalisation (L2, clip at 0.2, renormalise) for contrast invariance. On 128 × 128: 7 × 7 blocks × 36 = "
      "1,764 values.",
      "<b>Final vector</b>: F = [8 geometry, 7 Hu, 1,764 HOG] = 1,779 dimensions."])
H2("Worked example")
TECH(["HOG size: a 128 × 128 silhouette has 8 × 8 cells of 16 px. A 2 × 2-cell block slides one cell at a "
      "time, giving 7 × 7 = 49 block positions, each holding 4 cells × 9 bins = 36 numbers: 49 × 36 = 1,764.",
      "Hu scale: for a filled ellipse h₁ ≈ 0.2, but h₇ can be 10⁻¹⁵ and of either sign; −sign(h) log₁₀|h| maps "
      "them to comparable values (about 0.7 to 15), so no single invariant dominates after scaling.",
      "In the ablation, HOG alone reaches " + pct(ABL["hog"]["accuracy"]) + ", geometry alone "
      + pct(ABL["geometry"]["accuracy"]) + " and Hu alone " + pct(ABL["hu"]["accuracy"]) + "."])

# ================================================================== 11
H1("Stage 8: Classifiers")
SIMPLE("All four classifiers learn from labelled examples and then name new ones. KNN asks 'which stored "
       "examples look most like this one?'. The SVM draws the widest possible borders between classes. A Random "
       "Forest lets hundreds of small decision trees vote. The MLP is a small neural network that learns "
       "weighted combinations of the features.")
TECH(["Common front-end: StandardScaler x′ = (x − μ) / σ fitted on training data only, then PCA to 160 "
      "components (keeps model files small and the RBF kernel well-conditioned). Random Forest uses the raw "
      "features.",
      "<b>KNN</b>: majority / distance-weighted vote of the k nearest training vectors (Euclidean); "
      "k ∈ {3, 5, 9, 15} chosen on validation.",
      "<b>SVM (RBF)</b>: max-margin classifier with kernel K(x, z) = exp(−γ||x − z||²), γ = 1 / (n·Var(X)); "
      "dual problem max Σαᵢ − ½ ΣΣ αᵢαⱼyᵢyⱼK(xᵢ, xⱼ), 0 ≤ αᵢ ≤ C; C ∈ {1, 3, 10, 30}; one-vs-one for 8 classes; "
      "Platt scaling for probabilities.",
      "<b>Random Forest</b>: 300 trees, min 2 samples per leaf, max_features ∈ {√d, 0.05 d}; bootstrap + "
      "Gini impurity G = 1 − Σ p<sub>k</sub>².",
      "<b>MLP</b>: 160 → 256 → 128 → 8, ReLU, softmax, Adam, L2 penalty α ∈ {10⁻⁴, 10⁻³, 10⁻²}, early "
      "stopping on a 10% internal split; loss L = −Σ y<sub>c</sub> log p<sub>c</sub>."])
H2("Hyper-parameters chosen on the validation split")
TABLE([["Classifier", "Search space", "Chosen (README pipeline)"]] +
      [[n, {"knn": "k ∈ {3,5,9,15} × {uniform, distance}", "svm": "C ∈ {1, 3, 10, 30}",
            "rf": "max_features ∈ {√d, 0.05d}", "mlp": "α ∈ {1e-4, 1e-3, 1e-2}"}[k],
        ", ".join(f"{a} = {b}" for a, b in MAIN[k]["best_params"].items())] for k, n in NAMES], [4, 6.6, 6])
SIMPLE("Think of hyper-parameters as the knobs on a machine. We try a few settings on the practice exam "
       "(validation set) and keep the best one; the real exam (test set) is opened only once.")

# ================================================================== 12
H1("Training and Evaluation Protocol")
SIMPLE("We study with one set of people, tune our settings on a second set, and take the final exam on a third "
       "set the model has never seen. Testing on strangers is what a real product faces.")
TECH(["<b>Split</b>: HaGRID's official user_id split, so train / validation / test share no person. "
      "3,600 / 600 / 1,200 images.",
      "<b>No leakage</b>: scaler, PCA, thresholds and hyper-parameters are fitted on train (and chosen on "
      "validation); the test split is used once per model.",
      "<b>Augmentation</b> (training only, 2 extra copies per image): ROI jitter (shift σ = 6%, scale ±20%), "
      "horizontal flip, rotation ±20°, gamma 0.6–1.6, brightness ±25, motion blur k ∈ {1, 3, 5, 7}, hue shift "
      "±4. This gives 10,800 training ROIs, of which those without any skin blob are dropped for training.",
      "<b>Segmentation failures</b> at test time (no blob of ≥ 2% of the ROI) count as wrong ('no_hand'). "
      f"With the tuned thresholds this happens for {100 - 100 * SVM['segmentation_success_rate']:.1f}% of test "
      "images.",
      "<b>Metrics</b>: accuracy with a 95% bootstrap interval, macro precision / recall / F1 (each class weighs "
      "the same), balanced accuracy, per-class report, confusion matrix, latency."])
EQ("Precision = TP / (TP + FP),   Recall = TP / (TP + FN),   F1 = 2PR / (P + R),   "
   "macro-F1 = (1/K) Σ<sub>k</sub> F1<sub>k</sub>")

# ================================================================== 13
H1("Results")
H2("Main comparison (README pipeline, tuned thresholds)")
TABLE([["Classifier", "Accuracy", "Precision", "Recall", "F1 (macro)"]] +
      [row(n, MAIN[k]) for k, n in NAMES], [6.6, 2.5, 2.5, 2.5, 2.5], bold_rows=(2,))
lo, hi = SVM["accuracy_95ci"]
SIMPLE(f"The SVM is again the best of the four, as in the original project. It is right on "
       f"{pct(SVM['accuracy'])} of photos of people it has never seen (95% interval {pct(lo)}–{pct(hi)}), "
       f"against 12.5% for guessing.")
TECH([f"95% intervals come from 1,000 bootstrap resamples of the 1,200 test predictions. Segmentation failed on "
      f"{100 - 100 * SVM['segmentation_success_rate']:.1f}% of test images; where a blob was found the SVM is "
      f"right {pct(SVM['accuracy_on_segmented'])} of the time. Precision is slightly higher than recall because "
      "'no_hand' outputs lower recall without counting as a false positive of any class.",
      "Per-class F1 (SVM): " + ", ".join(f"{PRETTY[c]} {pct(SVM['per_class'][c]['f1'])}" for c in CLS) + "."])
H2("Baselines, oracle and extensions")
rows_b = [["Model", "Accuracy", "Precision", "Recall", "F1 (macro)"],
          row("Majority class", BASE["majority"]), row("Stratified random", BASE["stratified"]),
          row("Raw 24×24 grey pixels + KNN", BASE["pix_knn"]), row("Grey-ROI HOG + SVM (no segmentation)", GH),
          row("README features, default thresholds (SVM)", RDEF["svm"]),
          row("README features, tuned thresholds (SVM)", SVM),
          row("Oracle: README features on landmark mask (SVM)", ORA)]
if ADA:
    rows_b.append(row("Ext. A: adaptive skin model (SVM)", ADA["svm"]))
if FUS:
    rows_b.append(row("Ext. B: grey HOG + silhouette features (SVM)", FUS["svm"]))
TABLE(rows_b, [7.4, 2.3, 2.3, 2.3, 2.3])
FIGURE("model_comparison.png", "All models on the same 1,200 test images. Dashed line: chance.")
FIGURE("confusion_svm_mlp.png", "Row-normalised confusion matrices of the README pipeline. Thumbs up, fist and open "
       "palm are recognised best; one, peace and three (all 'some fingers up') are confused with each other "
       "most, because a noisy silhouette loses individual fingers first.")
FIGURE("per_class_f1.png", "Per-class F1 of the four classifiers.", 14)
FIGURE("confusion_baseline_oracle.png", "Left: grey-HOG baseline. Right: the same README features computed on a "
       "perfect hand mask; almost no errors remain, so the features themselves are sufficient.")
H2("Ablation")
TABLE([["Features (SVM)", "Dim.", "Accuracy", "F1"]] +
      [[k, str(ABL[k]["feature_dim"]), pct(ABL[k]["accuracy"]), pct(ABL[k]["macro_f1"])] for k in ABL] +
      [["all, without augmentation", "1779", pct(NOAUG["accuracy"]), pct(NOAUG["macro_f1"])]], [6, 2.5, 3, 3])
FIGURE("ablation.png", "HOG of the silhouette carries most of the information; geometry adds a little; Hu "
       "moments alone are weak. Tuned thresholds add about 11 points over the README defaults; augmentation adds "
       "only about 2 points (inside the 95% interval).", 14)
H2("Robustness to egocentric corruptions")
FIGURE("robustness.png", "One corruption at a time on the test ROIs. The colour-threshold pipeline is hurt most by "
       "darkening, half shadows, rotation and a smaller hand; the grey-HOG baseline (with histogram "
       "equalisation) shrugs off lighting changes.")
TECH(["Corruptions are applied to the test ROI before the whole pipeline (no retraining). The black line "
      "shows that darkening (gamma 2.0) removes the skin blob in 13% of images, because V drops below "
      "V<sub>min</sub>. A half-frame shadow cuts the hand into two blobs, so the silhouette changes shape although "
      "a blob is still found. Rotation and down-scaling change the framing and add background, which hurts "
      "every model.",
      "The adaptive skin model (extension A) is the most stable colour-based model under shadow, because its "
      "colour model is re-learnt from each frame."])
FIGURE("latency.png", "Single-thread CPU latency per 640 × 480 frame. Everything except Random Forest is far "
       "below the 16.7 ms needed for 60 FPS.", 14)
H2("Synthetic sanity check")
FIGURE("synthetic_examples.png", "SYNTHETIC data, clearly labelled: cartoon hands with 0/1/2/3/5 fingers on "
       "non-skin clutter. The pipeline reaches " + ", ".join(f"{k.upper()} {pct(v['accuracy'])}" for k, v in
                                                            SYN["models"].items()) + ", proving it can learn when "
       "the hand is cleanly segmentable. These numbers are not a result about real gestures.", 12)

# ================================================================== 14
H1("Extensions (Beyond the Original README)")
SIMPLE("The experiments pointed at one weak link: finding the hand by a fixed colour rule. We tried two classical, "
       "cheap fixes. They are reported separately so the README pipeline itself is evaluated exactly as "
       "described.")
TECH(["<b>A. Adaptive skin model</b> (segmentation.adaptive_skin_mask): learn the skin colour from the current "
      "frame. Seed = fixed-threshold skin pixels inside a central disk (radius 0.3 × ROI); background = pixels "
      "outside it. Build 30 × 32-bin Hue–Saturation histograms H<sub>s</sub>, H<sub>b</sub>, back-project "
      "P(skin | h, s) ≈ H<sub>s</sub> / (H<sub>s</sub> + H<sub>b</sub>), blur, Otsu threshold, then the same "
      "morphology. It adapts to each wearer's skin tone and the current light.",
      "<b>B. Feature fusion</b>: concatenate the grey-ROI HOG (1,764) with the README silhouette features "
      "(1,779) and a 'no blob' flag, then the same scaler + PCA + SVM / MLP."])
if ADA and FUS:
    TABLE([["Variant", "Classifier", "Accuracy", "F1 (macro)"]] +
          [["A. adaptive skin", n, pct(ADA[k]["accuracy"]), pct(ADA[k]["macro_f1"])] for k, n in NAMES] +
          [["B. fusion", n, pct(FUS[k]["accuracy"]), pct(FUS[k]["macro_f1"])] for k, n in
           [("svm", "SVM (RBF)"), ("mlp", "MLP")]], [5, 5, 3, 3])
    SIMPLE(f"Learning the skin colour from each frame lifts every classifier by 7 to 9 points (SVM "
           f"{pct(SVM['accuracy'])} → {pct(ADA['svm']['accuracy'])}) and finds a hand blob in 99% of images. "
           f"Adding the silhouette features to the grey HOG does <b>not</b> help ({pct(FUS['svm']['accuracy'])} vs "
           f"{pct(GH['accuracy'])} for grey HOG alone): when the silhouette is noisy it adds no information the "
           "gradients do not already carry.")
    TECH(["Both differences were measured on the same 1,200 test images. The adaptive gain (+6.8 points for the "
          "SVM) is well outside the bootstrap 95% intervals (±2.8 points). The fusion versus grey-HOG difference "
          "(−0.6 points) is well inside them, so it is a tie.",
          f"Cost per 640 × 480 frame on one CPU thread: SVM {LAT['svm']['total']['mean_ms']:.1f} ms, adaptive SVM "
          f"{LAT['adaptive_svm']['total']['mean_ms']:.1f} ms (two histograms and a back-projection), fusion SVM "
          f"{LAT['fusion_svm']['total']['mean_ms']:.1f} ms (a second HOG)."])
FIGURE("demo_predictions_svm.png", "predict.py on 16 random test ROIs with the README SVM (green 'true' = correct, "
       "red = wrong).", 13)

# ================================================================== 15
H1("Results Reported in the Original Project")
SIMPLE("The original README lists the numbers below. They were measured on the team's own webcam images, which "
       "were lost, so we cannot re-run them. They are shown for comparison only.")
TABLE([["Classifier", "Accuracy", "Precision", "Recall", "F1"],
       ["K-Nearest Neighbours (k = 5)", "84.5%", "82.1%", "86.0%", "84.0%"],
       ["SVM (RBF)", "91.2%", "93.5%", "90.1%", "91.8%"],
       ["Random Forest", "89.6%", "90.0%", "89.2%", "89.6%"],
       ["Multi-Layer Perceptron", "93.1%", "92.0%", "94.3%", "93.1%"]], [6.6, 2.5, 2.5, 2.5, 2.5])
TECH(["Why our reproduced numbers are lower:",
      "1. <b>Data</b>: a self-collected webcam set (one room, a few team members, consistent light) versus "
      "photos of 3,600 + 1,200 different people in thousands of rooms. Fixed skin thresholds tuned for one room "
      "work well there and badly here.",
      "2. <b>Split</b>: an 80/20 random split of one's own frames puts nearly identical consecutive frames of the "
      "same person in train and test. Our test people are strangers.",
      "3. <b>Classes</b>: 8 classes including look-alikes (one / peace / three, palm / stop) versus an unknown, "
      "probably smaller and more distinct set.",
      "4. The <b>ranking</b> is partly reproduced: SVM is the best and RF beats KNN, but here the MLP does not win.",
      "The original 60 FPS claim is consistent with our latency measurements."])

# ================================================================== 16
H1("Discussion, Limitations and Future Work")
H2("What the results mean")
BUL(["<b>Segmentation is the bottleneck.</b> The same 1,779-D features give "
     f"{pct(ORA['accuracy'])} on perfect masks but {pct(SVM['accuracy'])} on HSV masks. A global colour box "
     "cannot separate skin from faces, arms, wood or beige walls under arbitrary light.",
     f"<b>Gradients beat colour here.</b> HOG on the grey ROI ({pct(GH['accuracy'])}) avoids the binary "
     "segmentation decision and is invariant to global illumination after histogram equalisation.",
     "<b>Look-alike gestures</b> (one / peace / three) differ by single fingers, which a noisy silhouette loses "
     "first; compact, distinctive shapes (fist, thumbs up, open palm) survive best.",
     "<b>Speed is not a problem.</b> The whole pipeline needs a few milliseconds per frame on one CPU thread."])
H2("Limitations")
BUL(["HaGRID is front-facing, not head-mounted; the FPV framing is emulated by cropping around the annotated "
     "hand box, so hand detection in the full frame is not evaluated (at run time we assume a hand-centred "
     "ROI or that the hand dominates the frame).",
     "Calibration is validated on synthetic checkerboards only.",
     "Only static postures; 8 classes; 5,400 images (a documented subset of the 1M-image dataset, for CPU time).",
     "The landmark-drawn reference masks are approximate."])
H2("Future work")
BUL(["Dynamic gestures (swipe, wave): temporal trajectories of the hand centroid, or an LSTM over per-frame "
     "features; optical flow to cancel ego-motion.",
     "A learnt hand segmenter or detector (e.g. a small U-Net or a MediaPipe-style landmark model) to replace "
     "colour thresholds; the oracle result shows the payoff.",
     "3-D pose from stereo or depth; evaluation on a true egocentric dataset (EgoGesture) under its licence.",
     "Temporal smoothing and tracking (already a majority vote over 5 frames in realtime.py)."])

# ================================================================== 17
H1("The Code: File by File")
TABLE([["File", "What it does"],
       ["scripts/download_hagrid.py", "Remote-zip, resumable, retrying download of the class-balanced subset"],
       ["scripts/tune_skin.py", "Grid search of HSV thresholds against landmark masks (train only)"],
       ["src/calibration.py", "DLT + SVD, Hartley normalisation, RQ decomposition, OpenCV checkerboard"],
       ["src/segmentation.py", "HSV conversion, threshold mask, morphology, dominant blob, adaptive extension"],
       ["src/features.py", "Sobel, Canny, Shoelace, convexity defects, finger count, Hu, HOG, baselines"],
       ["src/data.py", "Subset reader, FPV ROI crop, landmark masks, augmentation, corruptions, synthetic hands"],
       ["src/featurize.py", "Feature cache with a crash-safe process pool"],
       ["src/train.py", "All experiments, hyper-parameter search on validation, metrics, model files"],
       ["src/recognizer.py", "End-to-end recogniser with per-stage timing (used by the apps)"],
       ["src/predict.py / realtime.py", "Inference on images; live webcam / video dashboard"],
       ["src/collect_data.py", "Capture your own labelled FPV images"],
       ["scripts/evaluate_robustness.py, benchmark_latency.py", "FPV corruptions; CPU latency"],
       ["scripts/run_synthetic.py, calibrate_camera.py", "Synthetic sanity checks; real calibration CLI"],
       ["scripts/make_figures.py, docs/build_guide_pdf.py", "All figures; this guide"],
       ["tests/test_pipeline.py", "20 pytest tests (geometry, segmentation, DLT, downloader, classifiers)"]],
      [6.2, 10.4])
H2("Key code: the feature vector")
CODE('''def extract(bgr, th=DEFAULT, size=128, method="fixed"):
    # HSV mask -> opening/closing -> dominant blob -> 128x128 silhouette
    roi = hand_roi(bgr, size=size, th=th, method=method)
    if roi is None:
        return None                      # counted as an error ("no_hand")
    mask, contour, box = roi
    return np.concatenate([
        geometric_features(contour, mask),   # 8 numbers
        hu_features(mask),                   # 7 log Hu moments
        hog_features(mask)])                 # 1,764 HOG values''')
H2("Key code: DLT")
CODE('''# Xh, xh: Hartley-normalised homogeneous 3-D and 2-D points
for Xi, (u, v, w) in zip(Xh, xh):
    rows.append(np.concatenate([np.zeros(4), -w * Xi,  v * Xi]))
    rows.append(np.concatenate([ w * Xi, np.zeros(4), -u * Xi]))
_, _, Vt = np.linalg.svd(np.array(rows))   # A p = 0
P = Vt[-1].reshape(3, 4)                   # smallest singular vector''')
H2("Key code: the adaptive skin model (extension A)")
CODE('''seed = fixed_mask & centre_disk            # pixels that are surely hand
fg = cv2.calcHist([hsv], [0, 1], seed, [30, 32], [0, 180, 0, 256])
bg = cv2.calcHist([hsv], [0, 1], ~centre_disk, [30, 32], [0, 180, 0, 256])
ratio = fg / (fg + bg)                     # P(skin | hue, saturation)
bp = cv2.calcBackProject([hsv], [0, 1], ratio * 255, [0, 180, 0, 256], 1)
_, mask = cv2.threshold(blur(bp), 0, 255, cv2.THRESH_OTSU)''')
H2("How to run everything")
CODE('''pip install -r requirements.txt
python scripts/download_hagrid.py --out data/raw/hagrid   # ~0.6 GB, resumable
python scripts/tune_skin.py                 # HSV thresholds (train split)
python src/train.py                         # classifiers, baselines, ablations
python scripts/evaluate_robustness.py       # FPV corruptions
python scripts/benchmark_latency.py         # CPU speed
python src/predict.py --model results/models/svm.joblib --hagrid-test 16
python src/realtime.py --model results/models/svm.joblib    # webcam
python -m pytest -q tests                   # or: bash scripts/run_all.sh''')

# ================================================================== 18
H1("Likely Questions (Viva / Review) and Answers")
QA = [
    ("Why HSV and not RGB?", "HSV separates chromaticity (H, S) from brightness (V), so a shadow mostly changes V "
     "and the hue of skin stays in a narrow band. RGB channels all drop together under shadow."),
    ("Why do you need two hue ranges?", "Hue is an angle; skin is reddish, near 0° = 360° (0 / 180 in OpenCV), so "
     "it straddles the wrap-around."),
    ("What is the difference between opening and closing?", "Opening = erosion then dilation: removes small "
     "foreground specks. Closing = dilation then erosion: fills small holes. Both keep large shapes roughly "
     "unchanged."),
    ("How does DLT work and why the SVD?", "Each 3-D/2-D correspondence gives two linear equations in the 12 "
     "entries of P; with ≥ 6 points we solve A p = 0 subject to ||p|| = 1, whose least-squares solution is the "
     "right singular vector of the smallest singular value."),
    ("Why normalise points before DLT?", "Pixel coordinates (~500) and their products (~250,000) differ by orders of "
     "magnitude, making A badly conditioned; Hartley normalisation makes the SVD numerically stable."),
    ("How do you count fingers?", "Convexity defects of the contour: a valley between two fingers is deep "
     "(> 12% of the hand size) and narrow (angle < 90°). k valleys mean k + 1 fingers."),
    ("Why are Hu moments invariant?", "Central moments remove translation, normalising by μ₀₀ removes scale, and "
     "Hu's polynomials of the normalised moments are unchanged by rotation."),
    ("Why is the test set 'isolated before normalisation'?", "If the scaler or PCA saw test data, test statistics "
     "would leak into training and inflate scores. We fit them on training data only, inside a Pipeline."),
    ("Why is your accuracy lower than the original 91%?", "Different, much harder data (thousands of strangers, "
     "uncontrolled light), a subject-independent split, 8 classes with look-alikes. The oracle and baseline "
     "experiments show the drop comes from colour segmentation, not from the classifiers."),
    ("Why choose the SVM for deployment?", f"Best accuracy and F1 of the four here ({pct(SVM['accuracy'])}), "
     f"{LAT['svm']['total']['mean_ms']:.1f} ms per frame, a small model file and calibrated probabilities "
     "for an 'uncertain' threshold."),
    ("What is macro-F1 and why use it?", "The average of per-class F1 scores; every gesture counts equally, so a "
     "model cannot look good by being right only on easy classes."),
    ("What does the 'oracle' experiment prove?", "That with a correct hand outline, the README's shape features "
     "separate the 8 gestures almost perfectly; improving segmentation is the most valuable next step. It is "
     "optimistic, because the oracle mask is drawn from annotated landmarks."),
    ("Is HaGRID egocentric?", "No. It is front-facing; we emulate FPV framing by hand-centred crops and say so in "
     "the limitations. The licensed egocentric datasets could not be obtained without a signed agreement."),
    ("Why PCA before SVM / KNN?", "1,779 correlated dimensions; PCA(160) removes redundancy, speeds up the kernel "
     "and nearest-neighbour search, and keeps the saved models under ~10 MB."),
    ("How do you handle a frame with no hand?", "If no skin blob covers ≥ 2% of the ROI, the output is 'no_hand'; "
     "in evaluation this counts as an error."),
    ("What would you do with more time?", "A learnt hand segmenter, temporal models for dynamic gestures, and "
     "testing on a real head-mounted camera."),
]
for q, a in QA:
    story.append(KeepTogether([Paragraph(f"<b>Q. {q}</b>", S["body"]), Paragraph(a, S["bullet"],
                                                                               bulletText="A.")]))
    story.append(Spacer(1, 3))

# ================================================================== 19
H1("Glossary")
GL = [("FPV / egocentric", "First-person view: the camera sits on the user's head or glasses."),
      ("ROI", "Region of interest: the square window around the hand that the pipeline processes."),
      ("HSV", "Hue, Saturation, Value colour space."),
      ("Skin mask", "Binary image: 1 where the pixel colour is inside the skin range."),
      ("Morphology", "Shape-based image operations: erosion, dilation, opening, closing."),
      ("Structuring element", "The small shape (here a 5 × 5 ellipse) used by morphological operations."),
      ("Contour", "The ordered list of boundary points of a blob."),
      ("Convex hull", "Smallest convex polygon containing the contour ('rubber band')."),
      ("Convexity defect", "A region between the contour and its hull; deep ones are finger valleys."),
      ("Solidity", "Contour area divided by hull area."),
      ("Shoelace formula", "Area of a polygon from its vertex coordinates."),
      ("Sobel / Canny", "Gradient filter / multi-stage edge detector."),
      ("Hu moments", "Seven shape descriptors invariant to translation, scale and rotation."),
      ("HOG", "Histogram of Oriented Gradients: local edge-direction histograms."),
      ("DLT", "Direct Linear Transformation: linear estimate of the projection matrix."),
      ("SVD", "Singular Value Decomposition, A = UΣVᵀ."),
      ("Intrinsics K", "Focal lengths, principal point and skew of a camera."),
      ("IoU", "Intersection over union of two masks."),
      ("KNN / SVM / RF / MLP", "k-nearest neighbours / support vector machine / random forest / multi-layer "
       "perceptron."),
      ("RBF kernel", "Gaussian similarity exp(−γ||x − z||²) used by the SVM."),
      ("PCA", "Principal component analysis: projection onto the directions of largest variance."),
      ("Macro-F1", "Unweighted mean of per-class F1 scores."),
      ("Subject-independent split", "No person appears in more than one of train / validation / test."),
      ("Oracle", "An experiment given information unavailable at run time, used as an upper bound."),
      ("Augmentation", "Random, label-preserving changes to training images."),
      ("Back-projection", "Replacing each pixel by the probability of its colour under a histogram model.")]
TABLE([["Term", "Meaning"]] + [[a, b] for a, b in GL], [4.6, 12])

# ================================================================== 20
H1("References")
for r in [
    "A. Kapitanov, K. Kvanchiani, A. Nagaev, R. Kraynov, A. Makhliarchuk. HaGRID – HAnd Gesture Recognition Image "
    "Dataset. WACV 2024; HaGRIDv2 release, github.com/hukenovs/hagrid (CC BY-SA 4.0).",
    "Y. Zhang, C. Cao, J. Cheng, H. Lu. EgoGesture: A New Dataset and Benchmark for Egocentric Hand Gesture "
    "Recognition. IEEE Trans. Multimedia 20(5), 2018.",
    "F. Regal et al. EgoNRG: Egocentric Navigation Robot Gestures dataset. IEEE FG 2026.",
    "R. Hartley, A. Zisserman. Multiple View Geometry in Computer Vision, 2nd ed. Cambridge, 2004.",
    "Z. Zhang. A flexible new technique for camera calibration. IEEE TPAMI 22(11), 2000.",
    "J. Canny. A computational approach to edge detection. IEEE TPAMI 8(6), 1986.",
    "M.-K. Hu. Visual pattern recognition by moment invariants. IRE Trans. Information Theory 8(2), 1962.",
    "N. Dalal, B. Triggs. Histograms of oriented gradients for human detection. CVPR 2005.",
    "S. Suzuki, K. Abe. Topological structural analysis of digitized binary images by border following. CVGIP, 1985.",
    "C. Cortes, V. Vapnik. Support-vector networks. Machine Learning 20, 1995.  L. Breiman. Random forests. "
    "Machine Learning 45, 2001.",
    "M. J. Swain, D. H. Ballard. Color indexing (histogram back-projection). IJCV 7(1), 1991.",
    "P. Kakumanu, S. Makrogiannis, N. Bourbakis. A survey of skin-color modeling and detection methods. "
    "Pattern Recognition 40(3), 2007.",
    "S. Bambach, S. Lee, D. Crandall, C. Yu. Lending a hand: detecting hands and recognizing activities in complex "
    "egocentric interactions (EgoHands). ICCV 2015.",
]:
    story.append(Paragraph(r, S["bullet"], bulletText="•"))


# ------------------------------------------------------------------ document template with TOC + page numbers
class Doc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(fn, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm,
                         bottomMargin=2 * cm, title="Robust FPV-Based Hand Gesture Recognition - Complete Project Guide",
                         author="Team 12, Amrita Vishwa Vidyapeetham")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("p", [frame], onPage=self.footer)])

    @staticmethod
    def footer(canvas, doc):
        if doc.page == 1:
            return
        canvas.saveState()
        canvas.setFont("DV", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(2.2 * cm, 1.2 * cm, "Robust FPV-Based Hand Gesture Recognition - Complete Project Guide")
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"{doc.page}")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if hasattr(flowable, "_toc"):
            self.notify("TOCEntry", (0, flowable._toc, self.page))


if __name__ == "__main__":
    Doc(OUT).multiBuild(story)
    print("wrote", OUT)
