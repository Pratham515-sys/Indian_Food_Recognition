import argparse
import re
import zipfile
from xml.sax.saxutils import escape as xml_escape
from pathlib import Path
import pymupdf
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image as RLImage,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
SCRATCH_DIR = Path(r"C:\Users\Prath\.gemini\antigravity\brain\30af7948-29d6-4279-9509-b8e4f057ef41\scratch")
OUT_PDF = ROOT / "Indian_Food_Recognition_Revised_Paper.pdf"
PAPER_PDF = PAPER_DIR / "Indian_Food_Recognition_Revised_Paper.pdf"

NAVY = colors.HexColor("#16335B")
ALT_ROW = colors.HexColor("#F4F7FB")
HL_ROW = colors.HexColor("#E8F0FA")
GRID_GRAY = colors.HexColor("#C5D0DF")

PAGE_W, PAGE_H = letter
MARGIN_L = 0.55 * inch
MARGIN_R = 0.55 * inch
MARGIN_T = 0.52 * inch
MARGIN_B = 0.54 * inch
GUTTER = 0.24 * inch
FULL_W = PAGE_W - MARGIN_L - MARGIN_R
COL_W = (FULL_W - GUTTER) / 2.0


def scaled_img(path: Path, max_w: float, max_h: float) -> RLImage:
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return RLImage(str(path), width=iw * ratio, height=ih * ratio)


def make_styles():
    s = {}
    s["title"] = ParagraphStyle(
        "Title", fontName="Times-Roman", fontSize=19.8, leading=22.8,
        alignment=TA_CENTER, spaceAfter=5, textColor=colors.black,
    )
    s["author"] = ParagraphStyle(
        "Author", fontName="Times-Roman", fontSize=10.3, leading=12.5,
        alignment=TA_CENTER, spaceAfter=2, textColor=colors.black,
    )
    s["affil"] = ParagraphStyle(
        "Affil", fontName="Times-Italic", fontSize=8.7, leading=10.8,
        alignment=TA_CENTER, spaceAfter=7, textColor=colors.black,
    )
    s["abstract"] = ParagraphStyle(
        "Abstract", fontName="Times-Bold", fontSize=8.5, leading=10.1,
        alignment=TA_JUSTIFY, spaceAfter=5, textColor=colors.black,
    )
    s["keywords"] = ParagraphStyle(
        "Keywords", fontName="Times-Bold", fontSize=8.3, leading=9.9,
        alignment=TA_JUSTIFY, spaceAfter=6, textColor=colors.black,
    )
    s["h1"] = ParagraphStyle(
        "H1", fontName="Times-Roman", fontSize=9.6, leading=11.6,
        alignment=TA_CENTER, spaceBefore=6.5, spaceAfter=3.0, keepWithNext=True,
    )
    s["h2"] = ParagraphStyle(
        "H2", fontName="Times-Italic", fontSize=9.1, leading=10.8,
        alignment=TA_LEFT, spaceBefore=4.5, spaceAfter=1.8, keepWithNext=True,
    )
    s["body"] = ParagraphStyle(
        "Body", fontName="Times-Roman", fontSize=8.9, leading=10.2,
        alignment=TA_JUSTIFY, firstLineIndent=11, spaceAfter=2.2,
    )
    s["tcap"] = ParagraphStyle(
        "TCap", fontName="Times-Roman", fontSize=7.8, leading=9.2,
        alignment=TA_CENTER, spaceBefore=3.5, spaceAfter=2.2, keepWithNext=True,
    )
    s["fcap"] = ParagraphStyle(
        "FCap", fontName="Times-Roman", fontSize=7.9, leading=9.4,
        alignment=TA_LEFT, spaceBefore=2.2, spaceAfter=4.5,
    )
    s["fcap_c"] = ParagraphStyle("FCapC", parent=s["fcap"], alignment=TA_CENTER)
    s["tfoot"] = ParagraphStyle(
        "TFoot", fontName="Times-Italic", fontSize=7.0, leading=8.3,
        alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=3.5,
    )
    s["th"] = ParagraphStyle(
        "TH", fontName="Times-Bold", fontSize=7.2, leading=8.5,
        textColor=colors.white, alignment=TA_LEFT,
    )
    s["th_c"] = ParagraphStyle("THC", parent=s["th"], alignment=TA_CENTER)
    s["th_r"] = ParagraphStyle("THR", parent=s["th"], alignment=TA_RIGHT)
    s["td"] = ParagraphStyle(
        "TD", fontName="Times-Roman", fontSize=7.15, leading=8.4,
        textColor=colors.black, alignment=TA_LEFT,
    )
    s["td_c"] = ParagraphStyle("TDC", parent=s["td"], alignment=TA_CENTER)
    s["td_r"] = ParagraphStyle("TDR", parent=s["td"], alignment=TA_RIGHT)
    s["td_b"] = ParagraphStyle("TDB", parent=s["td"], fontName="Times-Bold")
    s["td_bc"] = ParagraphStyle("TDBC", parent=s["td_b"], alignment=TA_CENTER)
    s["td_br"] = ParagraphStyle("TDBR", parent=s["td_b"], alignment=TA_RIGHT)
    s["ref"] = ParagraphStyle(
        "Ref", fontName="Times-Roman", fontSize=7.15, leading=8.35,
        alignment=TA_JUSTIFY, leftIndent=17, firstLineIndent=-17, spaceAfter=1.75,
    )
    return s


def styled_table(data, col_widths, highlight_rows=None, total_rows=None, extra_cmds=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.6),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, NAVY),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, NAVY),
        ("GRID", (0, 1), (-1, -1), 0.35, GRID_GRAY),
    ]
    for r in range(2, len(data), 2):
        cmds.append(("BACKGROUND", (0, r), (-1, r), ALT_ROW))
    for r in (highlight_rows or []):
        cmds.append(("BACKGROUND", (0, r), (-1, r), HL_ROW))
    for r in (total_rows or []):
        cmds.append(("BACKGROUND", (0, r), (-1, r), HL_ROW))
        cmds.append(("LINEABOVE", (0, r), (-1, r), 0.8, NAVY))
    if extra_cmds:
        cmds.extend(extra_cmds)
    t.setStyle(TableStyle(cmds))
    return t


def verify_citation_order(texts_in_order, total_refs: int):
    seen = []
    for txt in texts_in_order:
        # Remove HTML tags and check [k] citations (skip confidence intervals like [82.58%, 88.50%])
        clean = re.sub(r"<[^>]+>", "", txt)
        for m in re.finditer(r"\[(\d+)\]", clean):
            k = int(m.group(1))
            if k not in seen:
                seen.append(k)
    expected = list(range(1, total_refs + 1))
    assert seen == expected, f"Citations NOT strictly in first-appearance order!\nSeen:     {seen}\nExpected: {expected}"
    print(f"Citation order verified: strictly sequential [1]..[{total_refs}]!")


def build_pdf(repo_url: str):
    st = make_styles()

    TITLE_H = 1.22 * inch
    BODY_H_P1 = PAGE_H - MARGIN_T - MARGIN_B - TITLE_H - 0.08 * inch
    BODY_H_FULL = PAGE_H - MARGIN_T - MARGIN_B

    BANNER_T1_H = 2.08 * inch
    BODY_H_T1 = PAGE_H - MARGIN_T - MARGIN_B - BANNER_T1_H - 0.11 * inch

    BANNER_F3_H = 2.52 * inch
    BODY_H_F3 = PAGE_H - MARGIN_T - MARGIN_B - BANNER_F3_H - 0.10 * inch

    def make_two_col_frames(height):
        f_left = Frame(MARGIN_L, MARGIN_B, COL_W, height, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        f_right = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, height, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        return [f_left, f_right]

    pt_first = PageTemplate(
        id="FirstPage",
        frames=[
            Frame(MARGIN_L, MARGIN_B + BODY_H_P1 + 0.08 * inch, FULL_W, TITLE_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
            *make_two_col_frames(BODY_H_P1),
        ],
    )
    pt_twocol = PageTemplate(id="TwoCol", frames=make_two_col_frames(BODY_H_FULL))
    pt_top_t1 = PageTemplate(
        id="TopTableI",
        frames=[
            Frame(MARGIN_L, MARGIN_B + BODY_H_T1 + 0.11 * inch, FULL_W, BANNER_T1_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
            *make_two_col_frames(BODY_H_T1),
        ],
    )
    pt_top_f3 = PageTemplate(
        id="TopFig3",
        frames=[
            Frame(MARGIN_L, MARGIN_B + BODY_H_F3 + 0.10 * inch, FULL_W, BANNER_F3_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
            *make_two_col_frames(BODY_H_F3),
        ],
    )

    doc = BaseDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B,
        title="Dish Recognition and Calorie Estimation Using Indian Food Images",
        author="M Pratham",
    )
    doc.addPageTemplates([pt_first, pt_top_t1, pt_twocol, pt_top_f3])

    cite_log = []

    def P(text, style_key="body"):
        cite_log.append(text)
        return Paragraph(text, st[style_key])

    story = []

    # ---- PAGE 1 HEADER ----
    story.append(P("Dish Recognition and Calorie Estimation Using<br/>Indian Food Images", "title"))
    story.append(P("M Pratham", "author"))
    story.append(P("Department of Master of Computer Applications, NMAM Institute of Technology, Nitte (Deemed to be University), Karkala, India (USN: NN25MCA066)", "affil"))
    story.append(FrameBreak())
    story.append(NextPageTemplate("TopTableI"))

    # ---- PAGE 1 BODY ----
    safe_url = xml_escape(repo_url)
    abs_text = (
        "<i>Abstract</i>—Manual calorie logging is tedious and error-prone, limiting dietary monitoring for India’s growing "
        "diabetes and obesity burden. We present a CPU-deployable system for recognizing 16 Indian dishes plus a non-food "
        "class (<i>other</i>) and calorie estimation via per-100 g nutrition lookup, using two-stage MobileNetV2 transfer learning on "
        "7,750 images (6,502/713/535 split). On the test set, the deployed full-schedule run reaches 85.79% accuracy "
        "(95% Wilson CI: 82.58–88.50%) and 0.851 macro-F1 at 102.2 ms median CPU latency; under a lighter reduced schedule, "
        "MobileNetV2 averages 81.93±1.45% (3 seeds) vs. EfficientNetB3 (85.79%, 292.7 ms), ResNet50 (84.67%, 204.2 ms), "
        "and 224×224 InceptionV3 (81.68%, 265.5 ms), giving 2.0–2.9× lower CPU latency. A 0.75 threshold yields 94.03% "
        "selective accuracy at 78.32% coverage, 4.33% MS COCO non-food FAR, and 26.0% Food-101 near-OOD FAR. Lookup values "
        f"are audited against INDB; code, queries, and manifests are at:<br/><font face='Courier' size='7.2'>{safe_url}</font>"
    )
    abs_words = len(re.sub(r"<[^>]+>", "", abs_text).replace("Abstract—", "").split())
    print(f"PDF Abstract word count: {abs_words}")
    story.append(P(abs_text, "abstract"))
    story.append(P(
        "<i>Index Terms</i>—Indian food recognition, calorie estimation, MobileNetV2, transfer learning, selective classification, "
        "out-of-distribution rejection, nutritional lookup, Streamlit.",
        "keywords",
    ))

    story.append(P("I. INTRODUCTION", "h1"))
    story.append(P(
        "Metabolic noncommunicable diseases (NCDs) impose a large health burden in India: the ICMR-INDIAB-17 national "
        "survey across 113,043 adults reported weighted prevalences of 11.4% for diabetes, 15.3% for prediabetes, 28.6% "
        "for generalized obesity, and 39.5% for abdominal obesity [1], echoing WHO findings that diet is a key modifiable "
        "NCD risk factor [2]. Because manual meal logging is slow and unreliable, automated image-based dietary tools "
        "offer a practical alternative."
    ))
    story.append(P(
        "Most visual food benchmarks emphasize Western cuisine [3]. Indian dishes pose fine-grained visual challenges due "
        "to intra-class recipe diversity and inter-class similarity among flatbreads (<i>chapati</i> vs. <i>butter naan</i>), "
        "dark gravies (<i>dal makhani</i> vs. <i>kadai paneer</i>), and fried snacks (<i>samosa</i> vs. <i>pakode</i>). "
        "Practical deployment also requires rejecting non-food or uncertain inputs [4], [5], comparing lightweight CPU "
        "models against heavier backbones on the exact same split, and auditing lookup nutrition values against Indian "
        "food composition tables."
    ))
    story.append(P(
        "This paper contributes: (i) a 17-class split and automated SHA-256/dHash duplicate audit; (ii) same-split "
        "MobileNetV2 [6], ResNet50 [7], EfficientNetB3 [8], and InceptionV3 [9] evaluations with parameter counts and CPU "
        "latency; (iii) selective risk–coverage analysis plus far-OOD (MS COCO [10]) and near-OOD (Food-101 [3]) rejection "
        "tests; (iv) a nutrition lookup audit against the Indian Nutrient Databank (INDB) [11], [12] anchored in ICMR–NIN "
        "IFCT 2017 [13]; and (v) open code, crawler queries, and SHA-256 split manifests."
    ))

    story.append(P("II. RELATED WORK", "h1"))
    story.append(P(
        "Early wearable food logging was explored by Shroff et al. [14], who developed DiaWear using early neural "
        "classification with contextual metadata. Bossard et al. [3] standardized food classification with Food-101 "
        "(101 Western dishes; 50.76% random-forest top-1 accuracy). Subsequent CNN pipelines adopted ImageNet [15] "
        "transfer learning via InceptionV3 [9], ResNet50 [7], MobileNetV2 [6], and EfficientNet [8], while Nutrition5k "
        "[16] incorporated depth cues to estimate portion mass directly."
    ))
    story.append(P(
        "For Indian cuisine, Pandey et al. [17] proposed FoodNet, an ensemble of AlexNet, GoogLeNet, and ResNet achieving "
        "73.50% top-1 (94.40% top-5) accuracy on 50 Indian food classes. Rajayogi et al. [18] applied transfer learning to "
        "20 Indian dishes (500 images/class), reaching 87.9% with InceptionV3 versus 78.2%–78.9% for VGG and 69.9% for "
        "ResNet. Sathish et al. [19] reported 95.30% test accuracy using a custom CNN and image-processing calorie "
        "estimation. However, prior Indian food studies generally assume closed-set inputs without selective risk–coverage "
        "analysis [5], external far- and near-OOD rejection tests [4], same-split CPU latency comparisons, or validation "
        "against Indian food composition tables [11], [13]."
    ))

    story.append(P("III. DATASET AND EXPLORATORY DATA ANALYSIS", "h1"))
    story.append(P("A. Data Collection, Splits, Licensing, and OOD Benchmarks", "h2"))
    story.append(P(
        "Images for 16 Indian dishes were curated from public collections and expanded for minority classes using the Bing "
        "Image Crawler in <font face='Courier'>icrawler</font> [20]. A 17th non-food class (<i>other</i>) was gathered "
        "across 26 non-food and non-Indian queries (vehicles, animals, electronics, furniture, and Western foods). Table I "
        "reports exact per-class train (6,502), 10% validation (713), and held-out test (535) counts totaling 7,750 images "
        "(Fig. 1; 3.02× training-pool imbalance from 231 <i>samosa</i> to 697 <i>other</i>). To respect third-party "
        "copyrights, our public release shares only image metadata, SHA-256 checksums, split assignments, labels, and "
        "crawler search queries rather than redistributing raw downloaded images."
    ))
    story.append(P(
        "To test OOD rejection across two difficulty regimes, we assembled: (1) a <i>far-OOD</i> benchmark of 300 "
        "non-food images sampled deterministically (<font face='Courier'>seed=0</font>) from MS COCO val2017 [10] after "
        "excluding <i>food</i>, <i>kitchen</i>, <i>appliance</i>, and <i>dining table</i> annotations; and (2) a harder "
        "<i>near-OOD</i> benchmark of 200 unsupported-cuisine images from the Food-101 [3] test split (distributed as the "
        "“validation” split of <font face='Courier'>ethz/food101</font> on Hugging Face; 20 images each from <i>pizza</i>, "
        "<i>hamburger</i>, <i>french fries</i>, <i>sushi</i>, <i>spaghetti bolognese</i>, <i>caesar salad</i>, <i>ice cream</i>, "
        "<i>donuts</i>, <i>ramen</i>, and <i>tacos</i>). Several selected classes share visual cues with our Indian dishes "
        "(e.g., <i>ice cream</i> vs. <i>kulfi</i>, <i>donuts</i> vs. <i>jalebi</i>, <i>pizza</i> vs. <i>butter naan</i>), "
        "making this a realistic near-OOD test. A SHA-256 and perceptual dHash (≤ 4) check confirmed zero exact or "
        "near-duplicate overlap between these 200 Food-101 images and all 7,750 dataset images."
    ))

    # Jump to Page 2 TopTableI
    story.append(FrameBreak())
    story.append(NextPageTemplate("TwoCol"))

    # ---- PAGE 2 BANNER: TABLE I ----
    story.append(P("TABLE I<br/>PER-CLASS DATASET SPLIT (7,750 IMAGES) AND RECONCILED MOBILENETV2 TEST PERFORMANCE (535 TEST IMAGES; SINGLE DEPLOYED RUN)", "tcap"))
    t1_rows_raw = [
        ("Butter naan", 407, 45, 31, "0.88", "0.97", "0.92", "Kadai paneer", 461, 51, 39, "0.86", "0.92", "0.89"),
        ("Chai", 618, 68, 34, "0.94", "0.91", "0.93", "Kulfi", 357, 39, 25, "0.81", "0.88", "0.85"),
        ("Chapati", 261, 28, 35, "0.90", "0.80", "0.85", "Masala dosa", 279, 30, 30, "0.83", "0.80", "0.81"),
        ("Chole bhature", 609, 67, 42, "0.83", "0.90", "0.86", "Other", 628, 69, 37, "1.00", "0.51", "0.68"),
        ("Dal makhani", 432, 47, 34, "0.76", "0.85", "0.81", "Paani puri", 321, 35, 15, "0.73", "0.73", "0.73"),
        ("Dhokla", 247, 27, 28, "0.90", "0.93", "0.91", "Pakode", 289, 32, 30, "0.85", "0.73", "0.79"),
        ("Idli", 440, 48, 34, "0.88", "0.85", "0.87", "Pav bhaji", 382, 42, 31, "0.86", "0.97", "0.91"),
        ("Jalebi", 256, 28, 33, "0.97", "1.00", "0.99", "Samosa", 208, 23, 26, "0.77", "0.92", "0.84"),
        ("Kaathi rolls", 307, 34, 31, "0.82", "0.87", "0.84", "Total / Macro", "6,502", "713", "535", "0.86", "0.86", "0.85"),
    ]
    t1_data = [[
        Paragraph("Class", st["th"]), Paragraph("Train", st["th_r"]), Paragraph("Val", st["th_r"]), Paragraph("Test", st["th_r"]),
        Paragraph("Prec.", st["th_c"]), Paragraph("Rec.", st["th_c"]), Paragraph("F1", st["th_c"]),
        Paragraph("Class", st["th"]), Paragraph("Train", st["th_r"]), Paragraph("Val", st["th_r"]), Paragraph("Test", st["th_r"]),
        Paragraph("Prec.", st["th_c"]), Paragraph("Rec.", st["th_c"]), Paragraph("F1", st["th_c"]),
    ]]
    for idx, r in enumerate(t1_rows_raw):
        is_last = idx == len(t1_rows_raw) - 1
        t1_data.append([
            Paragraph(str(r[0]), st["td"]), Paragraph(str(r[1]), st["td_r"]), Paragraph(str(r[2]), st["td_r"]), Paragraph(str(r[3]), st["td_r"]),
            Paragraph(r[4], st["td_c"]), Paragraph(r[5], st["td_c"]), Paragraph(r[6], st["td_c"]),
            Paragraph(str(r[7]), st["td_b"] if is_last else st["td"]),
            Paragraph(str(r[8]), st["td_br"] if is_last else st["td_r"]),
            Paragraph(str(r[9]), st["td_br"] if is_last else st["td_r"]),
            Paragraph(str(r[10]), st["td_br"] if is_last else st["td_r"]),
            Paragraph(r[11], st["td_bc"] if is_last else st["td_c"]),
            Paragraph(r[12], st["td_bc"] if is_last else st["td_c"]),
            Paragraph(r[13], st["td_bc"] if is_last else st["td_c"]),
        ])
    t1_w = [0.96*inch, 0.43*inch, 0.36*inch, 0.36*inch, 0.42*inch, 0.42*inch, 0.38*inch] * 2
    s1 = FULL_W / sum(t1_w)
    t1_w = [w * s1 for w in t1_w]
    story.append(styled_table(
        t1_data, t1_w,
        extra_cmds=[
            ("LINEAFTER", (6, 0), (6, -1), 1.3, NAVY),
            ("LINEAFTER", (3, 0), (3, -1), 0.7, NAVY),
            ("LINEAFTER", (10, 0), (10, -1), 0.7, NAVY),
            ("BACKGROUND", (7, 9), (13, 9), HL_ROW),
        ],
    ))
    story.append(FrameBreak())

    # ---- PAGE 2 TWO-COLUMN BODY ----
    story.append(KeepTogether([
        scaled_img(FIG_DIR / "fig1_class_distribution.png", COL_W, 1.44 * inch),
        P("Fig. 1. Stacked per-class image counts across training (6,502), validation (713), and test (535) splits (mean = 456 images/class).", "fcap"),
    ]))

    story.append(P("B. Deduplication Procedure and Leakage Audit", "h2"))
    story.append(P(
        "Crawled folders were manually screened to discard corrupt files, watermarks, mislabeled items, and visible "
        "duplicates. A post-hoc automated audit over all 7,750 images using exact SHA-256 hashing and 64-bit perceptual "
        "difference hashing (dHash, Hamming distance ≤ 4) verified zero duplicates within the 535-image test set, 110 "
        "exact duplicate groups inside the training/validation pool, and 10 exact SHA-256 (11 dHash ≤ 4) cross-split "
        "overlaps between the training pool and test set (11/535 = 2.06%). All 11 overlapping test images were classified "
        "correctly by the deployed model; dropping them lowers accuracy by 0.29 pp from 85.79% (459/535) to 85.50% "
        "(448/524; macro-F1 0.848), confirming that the &lt;0.3 pp shift holds specifically because all 11 were predicted "
        "correctly. Crucially, the 110 within-train/val duplicate groups also imply train-to-validation leakage that "
        "weakens early stopping and checkpoint selection; removing all duplicates, re-splitting, and retraining remains "
        "necessary in future work."
    ))

    story.append(P("IV. METHODOLOGY", "h1"))
    story.append(P("A. Preprocessing, Augmentation, and Two-Stage Training", "h2"))
    story.append(P(
        "Images are converted to RGB, resized to 224 × 224 pixels, and scaled per each backbone’s convention ([0, 1] for "
        "MobileNetV2, channel-centered BGR for ResNet50, native [0, 255] for EfficientNetB3, and [−1, 1] for InceptionV3). Training batches apply "
        "random rotation (±20°), zoom (±20%), horizontal flip, and shifts (±10%); validation and test sets are unaugmented. "
        "Inverse-frequency class weights (<i>w<sub>c</sub> = N / (17 N<sub>c</sub>)</i>) counteract the 3.02× imbalance."
    ))
    story.append(P(
        "Removing ImageNet’s top from MobileNetV2 [6] yields a 1,280-D feature vector followed by "
        "<font face='Courier'>GlobalAveragePooling2D</font>, <font face='Courier'>BatchNormalization</font>, "
        "<font face='Courier'>Dense(128, ReLU)</font>, <font face='Courier'>Dropout(0.5)</font>, and "
        "<font face='Courier'>Dense(17, softmax)</font> (2.43M parameters). Training uses Adam in two stages: (1) frozen "
        "backbone for up to 25 epochs (lr = 10<super>-3</super>, EarlyStopping patience 5, ReduceLROnPlateau patience 3) "
        "and (2) unfreezing the top 20 layers for up to 30 epochs (lr = 10<super>-5</super>, patience 7), checkpointing "
        "best validation accuracy. Same-split ResNet50 [7], EfficientNetB3 [8], and InceptionV3 [9] share the same head, "
        "6,502/713/535 split, 224 × 224 size, and class weights, using cached Stage 1 features (+2 augmented passes) and "
        "early-stopped Stage 2 fine-tuning (≤12–15 epochs, patience 4). All "
        "Table II models were trained and benchmarked locally on a CPU-only Windows workstation (Intel64 CPU; single-image "
        "latency measured on <font face='Courier'>/CPU:0</font> via 10 warm-ups and 100 timed runs at batch size 1; logs "
        "archived in <font face='Courier'>paper/baseline_training_logs.txt</font>; an optional Colab GPU notebook is "
        "included solely for faster re-replication)."
    ))

    story.append(P("B. Selective Rejection, Nutrition Lookup, and Deployment", "h2"))
    story.append(P(
        "In the deployed Streamlit web app, predictions of <i>other</i> display <i>“Non-Food Image Detected,”</i> while "
        "predictions below maximum softmax confidence τ = 0.75 display <i>“Food Not Recognized.”</i> Because softmax "
        "thresholding alone struggles on visually similar unsupported cuisines (Section V.D), the live app supports an "
        "optional zero-shot CLIP ViT-B/16 [21] second-opinion filter that only rejects predictions without altering class "
        "labels; all quantitative metrics below evaluate pure MobileNetV2 without CLIP. Accepted dishes look up per-100 g "
        "energy, protein, carbohydrates, and fat from <font face='Courier'>nutrition.csv</font> (compiled from USDA "
        "FoodData Central [22] and FatSecret [23]), alongside macro charts, voice readout, and a daily meal tracker."
    ))

    story.append(P("V. RESULTS AND DISCUSSION", "h1"))
    story.append(P("A. Single-Run Accuracy, Confidence Intervals, and Seed Variance", "h2"))
    story.append(P(
        "Per-class precision, recall, and F1 are computed as Precision = <i>TP/(TP+FP)</i>, Recall = <i>TP/(TP+FN)</i>, "
        "and F1 = <i>2·Precision·Recall/(Precision+Recall)</i>. On all 535 held-out test images, the deployed single "
        "MobileNetV2 run correctly classifies 459 samples, reaching <b>85.79%</b> test accuracy (95% Wilson CI: "
        "<b>[82.58%, 88.50%]</b>; 10,000-resample 95% bootstrap CI: <b>[82.80%, 88.79%]</b>) and <b>0.851</b> macro-F1 "
        "(95% bootstrap CI: <b>[0.817, 0.880]</b>; weighted F1: 0.854). On the 524 strictly non-overlapping test images, "
        "accuracy is 85.50% (macro-F1 0.848)."
    ))
    story.append(P(
        "Because the deployed checkpoint is a single run trained with full online augmentation across both stages, we also "
        "ran 3 auxiliary random-seed MobileNetV2 trainings (seeds 0–2) on the same split under a faster cached-feature "
        "Stage 1 and early-stopped Stage 2 schedule, obtaining <b>81.93% ± 1.45%</b> accuracy (seeds: 81.50%, 80.75%, "
        "83.55%) and <b>0.810 ± 0.014</b> macro-F1. Because all three auxiliary seeds scored lower than 85.79%, we "
        "explicitly report 85.79% as a single deployed run and note that full-schedule multi-seed replication is needed "
        "to establish population mean accuracy."
    ))

    story.append(P("B. Same-Split Baselines with CPU Latency and Parameters", "h2"))
    story.append(P(
        "Table II compares the deployed full-schedule MobileNetV2 run against models trained under the lighter reduced "
        "schedule (cached Stage 1 features plus early-stopped Stage 2). The full-schedule MobileNetV2 run reaches "
        "accuracy comparable to reduced-schedule EfficientNetB3 (85.79%) and ResNet50 (84.67%); under the identical "
        "reduced schedule, however, MobileNetV2 averages 81.93% ± 1.45% across 3 seeds—below EfficientNetB3 and ResNet50 "
        "and roughly tied with 224 × 224 InceptionV3 (81.68%). MobileNetV2’s primary advantage is efficiency: 2.0–2.9× "
        "lower CPU latency (102.2 ms vs. 204.2–292.7 ms) and 4.5–9.8× fewer parameters (2.43M vs. 10.99–23.86M). All "
        "Table II models use identical 224 × 224 inputs (excluding native 299 × 299 InceptionV3) to hold resolution "
        "constant; full-schedule replication of all baselines, including native 299 × 299 InceptionV3, remains future work."
    ))

    t2_data = [
        [Paragraph("Backbone (Schedule)", st["th"]), Paragraph("Test Acc.", st["th_c"]), Paragraph("Macro-F1", st["th_c"]), Paragraph("Params", st["th_r"]), Paragraph("CPU (ms)", st["th_r"])],
        [Paragraph("MobileNetV2 [6] (full, 1 run)", st["td_b"]), Paragraph("85.79%", st["td_bc"]), Paragraph("0.851", st["td_bc"]), Paragraph("2.43M", st["td_br"]), Paragraph("102.2", st["td_br"])],
        [Paragraph("MobileNetV2 [6] (red., 3 seeds)", st["td"]), Paragraph("81.93±1.45%", st["td_c"]), Paragraph("0.810±0.01", st["td_c"]), Paragraph("2.43M", st["td_r"]), Paragraph("102.2", st["td_r"])],
        [Paragraph("EfficientNetB3 [8] (red., 1 run)", st["td"]), Paragraph("85.79%", st["td_c"]), Paragraph("0.847", st["td_c"]), Paragraph("10.99M", st["td_r"]), Paragraph("292.7", st["td_r"])],
        [Paragraph("ResNet50 [7] (red., 1 run)", st["td"]), Paragraph("84.67%", st["td_c"]), Paragraph("0.838", st["td_c"]), Paragraph("23.86M", st["td_r"]), Paragraph("204.2", st["td_r"])],
        [Paragraph("InceptionV3 [9] (red., 1 run)", st["td"]), Paragraph("81.68%", st["td_c"]), Paragraph("0.811", st["td_c"]), Paragraph("22.08M", st["td_r"]), Paragraph("265.5", st["td_r"])],
    ]
    cite_log.extend(["[6]", "[6]", "[8]", "[7]", "[9]"])
    t2_w = [1.44*inch, 0.61*inch, 0.54*inch, 0.46*inch, 0.48*inch]
    s2 = COL_W / sum(t2_w)
    t2_w = [w * s2 for w in t2_w]
    story.append(KeepTogether([
        P("TABLE II<br/>SAME-SPLIT MODEL COMPARISON ON 535 TEST IMAGES (FULL DEPLOYED RUN VS. REDUCED-SCHEDULE BASELINES)", "tcap"),
        styled_table(t2_data, t2_w, highlight_rows=[1]),
        P("Note: Identical 224×224 inputs (InceptionV3 natively targets 299×299) and 6,502/713/535 split. Red. = cached Stage 1 (+2 aug passes) + early-stopped Stage 2 (≤12–15 ep). Median CPU latency on /CPU:0 (mean ± SD: 102.4±7.5, 296.1±19.2, 204.8±11.0, 273.8±36.0 ms).", "tfoot"),
    ]))

    story.append(P("C. Per-Class Performance and Confusion Analysis", "h2"))
    story.append(P(
        "Table I and Fig. 2 present reconciled per-class metrics and the 17×17 confusion matrix summing strictly to 535. "
        "Visually distinct dishes lead: <i>jalebi</i> reaches 0.99 F1 (100% recall), followed by <i>chai</i> (0.93), "
        "<i>butter naan</i> (0.92), <i>dhokla</i> (0.91), and <i>pav bhaji</i> (0.91). Main errors stem from (i) overlapping "
        "textures—notably 6/30 <i>pakode</i> misclassified as <i>kadai paneer</i> and minor swaps among <i>chapati</i>, "
        "<i>butter naan</i>, and <i>masala dosa</i>—and (ii) <i>other</i> reaching 1.00 precision (zero food items falsely "
        "rejected) but 0.51 recall (19/37), with 18 diverse non-food samples spilling mainly into <i>dal makhani</i> (5) "
        "and <i>chole bhature</i> (3)."
    ))

    story.append(KeepTogether([
        scaled_img(FIG_DIR / "fig2_confusion_matrix.png", COL_W, 2.55 * inch),
        P("Fig. 2. Reconciled 17-class confusion matrix for MobileNetV2 across all 535 held-out test images (459 correct; 85.79% accuracy).", "fcap"),
    ]))

    story.append(P("D. Threshold Sweep, Risk–Coverage, and Far- vs. Near-OOD FAR", "h2"))
    story.append(P(
        "Without thresholding, the <i>other</i> class catches 28.33% of the 300 far-OOD MS COCO non-food images and only "
        "7.00% of the 200 near-OOD Food-101 unsupported dishes. Table III and Fig. 3 report coverage, selective accuracy, "
        "and false-accept rate (FAR: OOD inputs predicted as a food class with confidence ≥ τ) across τ ∈ [0.50, 0.95], "
        "including τ = 0.80 and 0.90. At the deployed <b>τ = 0.75</b> cutoff, coverage is <b>78.32%</b> (419/535), selective "
        "accuracy climbs to <b>94.03%</b> (AURC = 0.0326), far-OOD MS COCO FAR drops to <b>4.33%</b> (13/300), and "
        "test-<i>other</i> FAR falls to <b>2.70%</b> (1/37). On near-OOD Food-101 dishes, however, pure MobileNetV2 still "
        "exhibits <b>26.00%</b> FAR (52/200) at τ = 0.75 (14.50% at τ = 0.90). Notably, although the <i>other</i> class "
        "was trained on Bing-crawled Western food queries (pizza, burgers, pasta, sushi, sandwiches), it directly catches "
        "only 7.00% of Food-101 without thresholding—showing that limited negative queries do not generalize reliably to "
        "unseen images of similar cuisines and motivating our optional CLIP filter."
    ))

    t3_data = [
        [Paragraph("τ", st["th_c"]), Paragraph("Cov.", st["th_c"]), Paragraph("Sel. Acc.", st["th_c"]), Paragraph("COCO FAR", st["th_c"]), Paragraph("Food-101 FAR", st["th_c"]), Paragraph("other FAR", st["th_c"])],
        [Paragraph("0.50", st["td_c"]), Paragraph("93.08%", st["td_c"]), Paragraph("88.76%", st["td_c"]), Paragraph("21.33% (64)", st["td_c"]), Paragraph("53.50% (107)", st["td_c"]), Paragraph("18.92%", st["td_c"])],
        [Paragraph("0.70", st["td_c"]), Paragraph("80.93%", st["td_c"]), Paragraph("92.61%", st["td_c"]), Paragraph("6.67% (20)", st["td_c"]), Paragraph("31.50% (63)", st["td_c"]), Paragraph("8.11%", st["td_c"])],
        [Paragraph("0.75", st["td_bc"]), Paragraph("78.32%", st["td_bc"]), Paragraph("94.03%", st["td_bc"]), Paragraph("4.33% (13)", st["td_bc"]), Paragraph("26.00% (52)", st["td_bc"]), Paragraph("2.70%", st["td_bc"])],
        [Paragraph("0.80", st["td_c"]), Paragraph("75.89%", st["td_c"]), Paragraph("94.58%", st["td_c"]), Paragraph("3.33% (10)", st["td_c"]), Paragraph("20.50% (41)", st["td_c"]), Paragraph("2.70%", st["td_c"])],
        [Paragraph("0.85", st["td_c"]), Paragraph("72.52%", st["td_c"]), Paragraph("95.88%", st["td_c"]), Paragraph("2.00% (6)", st["td_c"]), Paragraph("17.50% (35)", st["td_c"]), Paragraph("0.00%", st["td_c"])],
        [Paragraph("0.90", st["td_c"]), Paragraph("68.79%", st["td_c"]), Paragraph("96.74%", st["td_c"]), Paragraph("1.67% (5)", st["td_c"]), Paragraph("14.50% (29)", st["td_c"]), Paragraph("0.00%", st["td_c"])],
        [Paragraph("0.95", st["td_c"]), Paragraph("64.11%", st["td_c"]), Paragraph("97.08%", st["td_c"]), Paragraph("0.67% (2)", st["td_c"]), Paragraph("10.00% (20)", st["td_c"]), Paragraph("0.00%", st["td_c"])],
    ]
    t3_w = [0.34*inch, 0.50*inch, 0.54*inch, 0.76*inch, 0.80*inch, 0.56*inch]
    s3 = COL_W / sum(t3_w)
    t3_w = [w * s3 for w in t3_w]
    story.append(KeepTogether([
        P("TABLE III<br/>THRESHOLD SWEEP ON 535 TEST, 300 MS COCO FAR-OOD, AND 200 FOOD-101 NEAR-OOD IMAGES", "tcap"),
        styled_table(t3_data, t3_w, highlight_rows=[3]),
        Spacer(1, 4),
    ]))

    story.append(P("E. Prior Work Context and Nutritional Lookup Validation", "h2"))
    story.append(P(
        "Table IV situates our study alongside verified literature (datasets and class counts differ, so accuracies are "
        "not directly comparable). Table V audits per-100 g energy entries in <font face='Courier'>nutrition.csv</font> "
        "(USDA [22] and FatSecret [23]) against the peer-reviewed INDB [11], [12] (anchored in IFCT 2017 [13]). Eight of "
        "our 16 dishes had direct single-recipe matches in the public INDB index; the remaining eight (<i>chai</i>, "
        "<i>jalebi</i>, <i>kaathi rolls</i>, <i>kadai paneer</i>, <i>kulfi</i>, <i>paani puri</i>, <i>pakode</i>, and "
        "<i>samosa</i>) could not be matched 1-to-1 because they were either absent as direct generic recipe entries or "
        "represented only by narrower sub-variants (e.g., <i>paneer pakora</i>) whose formulations are not equivalent to "
        "our generic class labels."
    ))

    t4_data = [
        [Paragraph("Study", st["th"]), Paragraph("Backbone", st["th"]), Paragraph("Classes", st["th_c"]), Paragraph("Top-1", st["th_c"]), Paragraph("OOD", st["th_c"])],
        [Paragraph("Bossard et al. [3]", st["td"]), Paragraph("Random Forest", st["td"]), Paragraph("101 (West.)", st["td_c"]), Paragraph("50.8%", st["td_c"]), Paragraph("No", st["td_c"])],
        [Paragraph("Pandey et al. [17]", st["td"]), Paragraph("CNN Ensemble", st["td"]), Paragraph("50 (Ind.)", st["td_c"]), Paragraph("73.5%", st["td_c"]), Paragraph("No", st["td_c"])],
        [Paragraph("Rajayogi et al. [18]", st["td"]), Paragraph("InceptionV3", st["td"]), Paragraph("20 (Ind.)", st["td_c"]), Paragraph("87.9%", st["td_c"]), Paragraph("No", st["td_c"])],
        [Paragraph("Sathish et al. [19]", st["td"]), Paragraph("Custom CNN", st["td"]), Paragraph("Indian", st["td_c"]), Paragraph("95.3%", st["td_c"]), Paragraph("No", st["td_c"])],
        [Paragraph("Ours (single run)", st["td_b"]), Paragraph("MobileNetV2", st["td_b"]), Paragraph("17 (16+OOD)", st["td_bc"]), Paragraph("85.8%", st["td_bc"]), Paragraph("Yes", st["td_bc"])],
    ]
    cite_log.extend(["[3]", "[17]", "[18]", "[19]"])
    t4_w = [1.05*inch, 0.83*inch, 0.72*inch, 0.48*inch, 0.45*inch]
    s4 = COL_W / sum(t4_w)
    t4_w = [w * s4 for w in t4_w]
    story.append(KeepTogether([
        P("TABLE IV<br/>CONTEXT AGAINST VERIFIED PRIOR FOOD RECOGNITION STUDIES", "tcap"),
        styled_table(t4_data, t4_w, highlight_rows=[5]),
        Spacer(1, 4),
    ]))

    t5_data = [
        [Paragraph("Dish", st["th"]), Paragraph("App (kcal)", st["th_r"]), Paragraph("INDB (kcal)", st["th_r"]), Paragraph("Δ (kcal)", st["th_r"]), Paragraph("|% Diff|", st["th_r"])],
        [Paragraph("Butter naan", st["td"]), Paragraph("322", st["td_r"]), Paragraph("286.5", st["td_r"]), Paragraph("+35.5", st["td_r"]), Paragraph("12.4%", st["td_r"])],
        [Paragraph("Chapati", st["td"]), Paragraph("297", st["td_r"]), Paragraph("202.3", st["td_r"]), Paragraph("+94.7", st["td_r"]), Paragraph("46.8%", st["td_r"])],
        [Paragraph("Chole (curry)", st["td"]), Paragraph("142", st["td_r"]), Paragraph("140.7", st["td_r"]), Paragraph("+1.3", st["td_r"]), Paragraph("0.9%", st["td_r"])],
        [Paragraph("Dal makhani", st["td"]), Paragraph("181", st["td_r"]), Paragraph("74.0", st["td_r"]), Paragraph("+107.0", st["td_r"]), Paragraph("144.6%", st["td_r"])],
        [Paragraph("Dhokla", st["td"]), Paragraph("300", st["td_r"]), Paragraph("216.5", st["td_r"]), Paragraph("+83.5", st["td_r"]), Paragraph("38.6%", st["td_r"])],
        [Paragraph("Idli", st["td"]), Paragraph("128", st["td_r"]), Paragraph("137.5", st["td_r"]), Paragraph("−9.5", st["td_r"]), Paragraph("6.9%", st["td_r"])],
        [Paragraph("Masala dosa", st["td"]), Paragraph("188", st["td_r"]), Paragraph("164.6", st["td_r"]), Paragraph("+23.4", st["td_r"]), Paragraph("14.2%", st["td_r"])],
        [Paragraph("Pav bhaji", st["td"]), Paragraph("107", st["td_r"]), Paragraph("96.5", st["td_r"]), Paragraph("+10.5", st["td_r"]), Paragraph("10.9%", st["td_r"])],
        [Paragraph("Mean / Median AE", st["td_b"]), Paragraph("", st["td_r"]), Paragraph("", st["td_r"]), Paragraph("45.7 / 29.5", st["td_br"]), Paragraph("kcal", st["td_br"])],
    ]
    t5_w = [0.95*inch, 0.65*inch, 0.68*inch, 0.65*inch, 0.60*inch]
    s5 = COL_W / sum(t5_w)
    t5_w = [w * s5 for w in t5_w]
    story.append(KeepTogether([
        P("TABLE V<br/>PER-100 G ENERGY VALIDATION AGAINST INDB [11], [12] (8 MATCHED DISHES)", "tcap"),
        styled_table(t5_data, t5_w, total_rows=[9], extra_cmds=[("SPAN", (0, 9), (2, 9))]),
        Spacer(1, 3),
    ]))

    story.append(P(
        "Four dishes (<i>idli</i>, <i>pav bhaji</i>, <i>butter naan</i>, and <i>masala dosa</i>) agree within 6.9%–14.2% of "
        "INDB, and <i>chole bhature</i> (142 kcal) tracks INDB chickpea curry (140.7 kcal), showing that the generic entry "
        "reflects the curry component rather than deep-fried <i>bhatura</i>. The largest gap occurs on <i>dal makhani</i> "
        "(+107.0 kcal/100 g): INDB’s 74.0 kcal/100 g entry is itself unusually low and may reflect a relatively dilute "
        "household recipe, whereas commercial entries incorporate denser butter and cream (717 and 340 kcal/100 g in "
        "USDA [22]; see also [24] for general background on elevated restaurant meal energy). Differences in moisture or "
        "cooking fat may similarly reflect the gaps for <i>chapati</i> (+94.7 kcal) and <i>dhokla</i> (+83.5 kcal), "
        "yielding an overall MAE of 45.7 kcal/100 g (median AE: 29.5 kcal/100 g)."
    ))

    # Next page (Page 4) gets full-width TopFig3 banner!
    story.append(NextPageTemplate("TopFig3"))
    story.append(FrameBreak())
    story.append(NextPageTemplate("TwoCol"))

    # ---- PAGE 4 TOP BANNER: FIG 3 ----
    story.append(scaled_img(FIG_DIR / "fig3_risk_coverage.png", FULL_W * 0.92, 2.15 * inch))
    story.append(P(
        "Fig. 3. (a) Selective risk–coverage curve on the 535 test images (AURC = 0.0326) highlighting τ = 0.75. "
        "(b) Threshold sweep comparing selective accuracy, coverage, MS COCO val2017 far-OOD non-food FAR, and Food-101 near-OOD unsupported-dish FAR across τ ∈ [0.50, 0.95].",
        "fcap_c",
    ))
    story.append(FrameBreak())

    # ---- PAGE 4 TWO-COLUMN BODY ----
    story.append(P("VI. CONCLUSION AND FUTURE WORK", "h1"))
    story.append(P(
        "We demonstrated a lightweight, CPU-deployable Indian food recognition and per-100 g nutritional lookup system "
        "built with MobileNetV2 transfer learning and deployed in Streamlit. On the same split, the deployed full-schedule "
        "MobileNetV2 matches reduced-schedule ResNet50 and EfficientNetB3 (scoring 81.93% ± 1.45% under the identical "
        "reduced schedule) while offering 2.0–2.9× lower CPU latency and 4.5–9.8× fewer parameters, while 75% softmax thresholding "
        "strongly curbs far-OOD non-food false accepts but leaves near-OOD unsupported cuisines challenging without "
        "vision-language verification. Our post-hoc duplicate and INDB nutrition audits further expose residual web-crawl "
        "overlap and recipe-driven calorie variance."
    ))
    story.append(P(
        "Future work will: (1) deduplicate all splits prior to training and run 5 full-schedule seeds across all backbones "
        "(including 299 × 299 InceptionV3); (2) expand from "
        "16 to 50 regional Indian dishes across North, South, East, and West Indian cuisines (≥ 500 deduplicated "
        "images/class); (3) standardize all lookup entries directly on INDB/IFCT 2017; and (4) integrate portion-size "
        "estimation [16] and quantized mobile deployment. Source code, training logs, crawler queries, and SHA-256 split "
        f"manifests are available at:<br/><font face='Courier' size='7.2'>{safe_url}</font>"
    ))

    story.append(P("REFERENCES", "h1"))
    refs = [
        "[1] R. M. Anjana et al., “Metabolic non-communicable disease health report of India: the ICMR-INDIAB national cross-sectional study (ICMR-INDIAB-17),” <i>Lancet Diabetes Endocrinol.</i>, vol. 11, no. 7, pp. 474–489, 2023.",
        "[2] World Health Organization, “Noncommunicable diseases country profiles 2018,” WHO, Geneva, Switzerland, 2018.",
        "[3] L. Bossard, M. Guillaumin, and L. Van Gool, “Food-101—Mining discriminative components with random forests,” in <i>Proc. Eur. Conf. Comput. Vis. (ECCV)</i>, 2014, pp. 446–461.",
        "[4] D. Hendrycks and K. Gimpel, “A baseline for detecting misclassified and out-of-distribution examples in neural networks,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2017.",
        "[5] Y. Geifman and R. El-Yaniv, “Selective classification for deep neural networks,” in <i>Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, 2017, pp. 4878–4887.",
        "[6] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted residuals and linear bottlenecks,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2018, pp. 4510–4520.",
        "[7] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2016, pp. 770–778.",
        "[8] M. Tan and Q. V. Le, “EfficientNet: Rethinking model scaling for convolutional neural networks,” in <i>Proc. Int. Conf. Mach. Learn. (ICML)</i>, 2019, pp. 6105–6114.",
        "[9] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, “Rethinking the Inception architecture for computer vision,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2016, pp. 2818–2826.",
        "[10] T.-Y. Lin et al., “Microsoft COCO: Common objects in context,” in <i>Proc. Eur. Conf. Comput. Vis. (ECCV)</i>, 2014, pp. 740–755.",
        "[11] A. Vijayakumar, H. B. Dubasi, A. Awasthi, and L. M. Jaacks, “Development of an Indian food composition database,” <i>Curr. Dev. Nutr.</i>, vol. 8, no. 7, p. 103790, Jul. 2024.",
        "[12] A. Vijayakumar, H. B. Dubasi, A. Awasthi, and L. M. Jaacks, “Corrigendum to ‘Development of an Indian food composition database’,” <i>Curr. Dev. Nutr.</i>, vol. 9, no. 5, p. 107450, May 2025, doi: 10.1016/j.cdnut.2025.107450.",
        "[13] T. Longvah, R. Ananthan, K. Bhaskarachary, and K. Venkaiah, <i>Indian Food Composition Tables (IFCT) 2017</i>. Hyderabad, India: National Institute of Nutrition, ICMR, 2017.",
        "[14] G. Shroff, A. Smailagic, and D. P. Siewiorek, “Wearable context-aware food recognition for calorie monitoring,” in <i>Proc. IEEE Int. Symp. Wearable Comput. (ISWC)</i>, 2008, pp. 119–120.",
        "[15] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “ImageNet: A large-scale hierarchical image database,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2009, pp. 248–255.",
        "[16] Q. Thames et al., “Nutrition5k: Towards automatic nutritional understanding of generic food,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2021, pp. 8903–8911.",
        "[17] P. Pandey, A. Deepthi, B. Mandal, and N. B. Puhan, “FoodNet: Recognizing foods using ensemble of deep networks,” <i>IEEE Signal Process. Lett.</i>, vol. 24, no. 12, pp. 1758–1762, Dec. 2017.",
        "[18] J. R. Rajayogi, G. Manjunath, and G. Shobha, “Indian food image classification with transfer learning,” in <i>Proc. IEEE Int. Conf. Comput. Syst. Inf. Technol. Sustain. Solut. (CSITSS)</i>, 2019, pp. 1–4.",
        "[19] S. Sathish, S. Ashwin, M. A. Quadir, and L. K. Pavithra, “Analysis of convolutional neural networks on Indian food detection and estimation of calories,” <i>Mater. Today: Proc.</i>, vol. 62, pp. 4665–4670, 2022.",
        "[20] K. Chen, “icrawler: A mini framework for image crawlers,” GitHub, 2019. [Online]. Available: https://github.com/hellock/icrawler",
        "[21] A. Radford et al., “Learning transferable visual models from natural language supervision,” in <i>Proc. Int. Conf. Mach. Learn. (ICML)</i>, 2021, pp. 8748–8763.",
        "[22] USDA Agricultural Research Service, “FoodData Central,” 2024. [Online]. Available: https://fdc.nal.usda.gov/",
        "[23] FatSecret, “FatSecret Food and Nutrition Database,” 2024. [Online]. Available: https://www.fatsecret.com/",
        "[24] S. B. Roberts et al., “Measured energy content of frequently purchased restaurant meals: multi-country cross sectional study,” <i>BMJ</i>, vol. 363, p. k4864, Dec. 2018.",
    ]

    # Verify strict sequential first-appearance citation ordering BEFORE adding refs list
    verify_citation_order(cite_log, len(refs))

    for r in refs:
        story.append(Paragraph(r, st["ref"]))

    doc.build(story)
    PAPER_PDF.write_bytes(OUT_PDF.read_bytes())

    # Also update main.tex URL if custom --repo-url passed, and rebuild overleaf_upload.zip
    tex_path = PAPER_DIR / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")
    tex = re.sub(r"\\newcommand\{\\RepoURL\}\{[^}]+\}", lambda _: f"\\newcommand{{\\RepoURL}}{{{repo_url}}}", tex)
    tex_path.write_text(tex, encoding="utf-8")

    zp = PAPER_DIR / "overleaf_upload.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(PAPER_DIR / "main.tex", "main.tex")
        zf.write(PAPER_DIR / "references.bib", "references.bib")
        for f in sorted(FIG_DIR.glob("*.pdf")):
            zf.write(f, f"figures/{f.name}")

    pdf = pymupdf.open(str(OUT_PDF))
    print(f"Generated {OUT_PDF} -> {len(pdf)} pages ({OUT_PDF.stat().st_size:,} bytes)")
    print(f"Rebuilt {zp} ({zp.stat().st_size:,} bytes)")
    prev_dir = SCRATCH_DIR / "pdf_pages"
    prev_dir.mkdir(parents=True, exist_ok=True)
    for old in prev_dir.glob("*.png"):
        old.unlink()
    for i, page in enumerate(pdf):
        pix = page.get_pixmap(dpi=150)
        pix.save(str(prev_dir / f"page_{i+1}.png"))
    pdf.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/Pratham515-sys/Indian_Food_Recognition")
    args = ap.parse_args()
    build_pdf(args.repo_url)
