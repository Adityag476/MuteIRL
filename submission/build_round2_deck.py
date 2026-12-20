#!/usr/bin/env python3
"""Generate updated 8-slide MuteIRL Round 2 pitch deck (16:9, editable PPTX).

Preserves the exact dark-slate/off-white/teal visual identity of the Round 1 deck
and adds Round 2 working Android prototype screenshots, verified emulator benchmarks,
real ECAPA trace results, bug fixes, and honest next steps.
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PITCH = os.path.join(ROOT, "pitch")
ASSETS = os.path.join(PITCH, "assets")
SUB = os.path.join(ROOT, "submission")
OUT_PPTX = os.path.join(PITCH, "MuteIRL_iQOO_Submission.pptx")

# Brand Palette (consistent with Round 1 deck + Android app)
DARK = RGBColor(0x0F, 0x17, 0x2A)       # #0F172A
CARD_DARK = RGBColor(0x1E, 0x29, 0x3B)  # #1E293B
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)   # #F8FAFC
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL = RGBColor(0x14, 0xB8, 0xA6)       # #14B8A6
TEAL_DARK = RGBColor(0x0F, 0x76, 0x6E)  # #0F766E
TEAL_SOFT = RGBColor(0xCC, 0xFB, 0xF1)  # #CCFBF1
AMBER = RGBColor(0xF5, 0x9E, 0x0B)      # #F59E0B
RED = RGBColor(0xEF, 0x44, 0x44)        # #EF4444
SLATE = RGBColor(0x33, 0x41, 0x55)      # #334155
MUTED = RGBColor(0x64, 0x74, 0x8B)      # #64748B
BORDER = RGBColor(0xCB, 0xD5, 0xE1)     # #CBD5E1
LIGHT_SLATE = RGBColor(0xCB, 0xD5, 0xE1)

FONT = "Segoe UI"
TOTAL_SLIDES = 8


def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def rect(slide, left, top, width, height, fill_color=None, line_color=None, line_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        try:
            sh.adjustments[0] = 0.04
        except Exception:
            pass
    if fill_color is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_color
    else:
        sh.fill.background()
    if line_color is not None:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    return sh


def textbox(slide, left, top, width, height, text="", size=12, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    return tb


def rich_bullets(slide, left, top, width, height, items, size=12, color=DARK, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r1 = p.add_run()
        r1.text = f"• {lead} "
        r1.font.name = FONT
        r1.font.size = Pt(size)
        r1.font.bold = True
        r1.font.color.rgb = DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = color
    return tb


def chrome(slide, kicker, title, slide_num):
    set_bg(slide, LIGHT_BG)
    rect(slide, 0, 0, 13.333, 0.08, fill_color=TEAL)
    textbox(slide, 0.55, 0.24, 10.5, 0.30, kicker.upper(), size=10, color=TEAL_DARK, bold=True)
    textbox(slide, 0.55, 0.50, 12.23, 0.58, title, size=23, color=DARK, bold=True)
    rect(slide, 0.55, 1.12, 12.23, 0.02, fill_color=BORDER)
    rect(slide, 0.55, 6.95, 12.23, 0.012, fill_color=BORDER)
    textbox(slide, 0.55, 7.02, 9.5, 0.30, "MuteIRL  |  iQOO Open Innovation — Round 2 Prototype  |  100% On-Device Audio Focus", size=9.5, color=MUTED)
    textbox(slide, 11.50, 7.02, 1.28, 0.30, f"{slide_num} / {TOTAL_SLIDES}", size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)


def add_pic_fit(slide, path, left, top, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    ox = left + (max_w - w) / 2.0
    oy = top + (max_h - h) / 2.0
    return slide.shapes.add_picture(path, Inches(ox), Inches(oy), width=Inches(w), height=Inches(h)), (ox, oy, w, h)


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------- SLIDE 1: COVER ----------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, DARK)
    rect(s1, 0, 0, 0.24, 7.5, fill_color=TEAL)

    pill = rect(s1, 0.85, 1.25, 4.35, 0.40, fill_color=TEAL_DARK, rounded=True)
    textbox(s1, 0.85, 1.25, 4.35, 0.40, "ROUND 2  •  OPEN INNOVATION PROTOTYPE", size=10.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    textbox(s1, 0.85, 1.90, 11.4, 1.05, "MuteIRL", size=58, color=WHITE, bold=True)
    textbox(s1, 0.85, 2.95, 11.4, 0.72, 'A "Solo" Button for Real-Life Conversations — 100% On-Device', size=24, color=TEAL_SOFT, bold=True)
    textbox(s1, 0.85, 3.80, 10.8, 0.85,
            "Point your phone at one person in a noisy room, tap their face, and after a 3-second voice lock hear only them in your wired earphones. Working Android APK built with Kotlin, C++ Oboe, sherpa-onnx & ECAPA Guard — zero cloud.",
            size=14.5, color=LIGHT_SLATE)

    kpis = [
        ("+12.90 dB", "Median voice isolation across 8 speaker pairs (16 speakers, 0 dB equal-volume mix)"),
        ("53.6 dB Parity", "Verified live inside Android 16 (golden FM1 SI-SDR >= 30 dB PASS, 2 threads)"),
        ("Working APK", "arm64-v8a build + 4/4 unit tests + Phone Lab benchmark + real A/B audio demo"),
    ]
    for i, (big, desc) in enumerate(kpis):
        x = 0.85 + i * 3.95
        rect(s1, x, 5.10, 3.68, 1.42, fill_color=CARD_DARK, line_color=RGBColor(0x33, 0x41, 0x55), line_pt=1.0, rounded=True)
        rect(s1, x, 5.10, 3.68, 0.08, fill_color=TEAL)
        textbox(s1, x + 0.22, 5.26, 3.24, 0.48, big, size=24, color=TEAL, bold=True)
        textbox(s1, x + 0.22, 5.76, 3.24, 0.65, desc, size=11, color=LIGHT_SLATE)

    textbox(s1, 0.85, 6.82, 11.4, 0.35, "github.com/Adityag476/MuteIRL  •  Apache-2.0 Stack (VoxLock + ECAPA-TDNN + sherpa-onnx + Oboe)", size=10.5, color=MUTED)

    # ---------- SLIDE 2: PROBLEM & USERS ----------
    s2 = prs.slides.add_slide(blank)
    chrome(s2, "01 / Problem & Target Users", "ANC headphones block traffic, not the person talking next to you", 2)

    rect(s2, 0.55, 1.40, 5.95, 5.20, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    rect(s2, 0.55, 1.40, 5.95, 0.08, fill_color=TEAL)
    textbox(s2, 0.82, 1.65, 5.40, 0.40, "The Problem", size=18, color=DARK, bold=True)
    rich_bullets(s2, 0.82, 2.20, 5.40, 4.10, [
        ("ANC fails on human speech:", "Active noise cancellation cancels steady low-frequency noise (traffic, AC hum, fans) but passes competing voices straight through."),
        ("Severe listening fatigue:", "In cafés, classrooms, and open offices, people constantly strain, lean in, or repeatedly ask others to repeat themselves."),
        ("Cloud AI breaks live flow:", "Network round-trips add audible lag that disrupts face-to-face conversation timing and lip-sync."),
        ("Bystander privacy risk:", "Streaming nearby strangers' private conversations to remote servers is unacceptable in public spaces."),
    ], size=12.5, color=SLATE, space_after=14)

    rect(s2, 6.83, 1.40, 5.95, 3.45, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    rect(s2, 6.83, 1.40, 5.95, 0.08, fill_color=TEAL_DARK)
    textbox(s2, 7.10, 1.65, 5.40, 0.40, "Who Has This Problem", size=18, color=DARK, bold=True)
    rich_bullets(s2, 7.10, 2.18, 5.40, 2.45, [
        ("Students & study groups:", "Following a professor, tutor, or study partner in noisy lecture halls and campus cafés."),
        ("Remote & hybrid workers:", "Holding 1-on-1 conversations or calls in crowded coworking spaces and open-plan offices."),
        ("Everyday public listeners:", "Anyone dealing with the \"cocktail party problem\" in restaurants, transit hubs, or social gatherings."),
    ], size=12.5, color=SLATE, space_after=11)

    rect(s2, 6.83, 5.05, 5.95, 1.55, fill_color=TEAL_SOFT, line_color=TEAL, line_pt=1.0, rounded=True)
    textbox(s2, 7.10, 5.20, 5.40, 0.34, "Product Positioning & Hardware Access", size=14, color=TEAL_DARK, bold=True)
    textbox(s2, 7.10, 5.56, 5.40, 0.92,
            "Prior work (UW Look Once to Hear, CHI 2024) required custom headset hardware. MuteIRL brings real-time voice focus to an ordinary Android phone + wired earphones. Positioned strictly as a conversation-focus utility, not a medical or hearing-aid device.",
            size=11.2, color=DARK)

    # ---------- SLIDE 3: LOOK -> LOCK -> LISTEN ----------
    s3 = prs.slides.add_slide(blank)
    chrome(s3, "02 / Product Flow", "Look → Lock → Listen: Tap a face once, then put the phone down", 3)

    steps = [
        ("STEP 1: LOOK", "Point & Tap Face", TEAL_DARK,
         "Point the phone camera at the person you want to hear (~1–2 m away) and tap their face box on screen. Fallback: Quick 3 s Audio Lock.",
         "Zero manual setup, pre-enrolled contacts, or cloud speaker IDs required."),
        ("STEP 2: LOCK (~3 s)", "Lip-Gated Enrollment", TEAL,
         "ML Kit face contours track lip movement and capture 3.0 s of 16 kHz audio ONLY while the tapped person speaks and other visible faces stay quiet.",
         "Plays a preview (\"Is this them? Yes / Retake\") and deletes the temp WAV immediately after enrolling."),
        ("STEP 3: LISTEN (LIVE)", "Camera-Off Voice Focus", DARK,
         "The camera shuts off immediately. On-device VoxLock int8 isolates the locked voice into wired earphones via Android Oboe.",
         "The lock follows the voiceprint—not the camera—so the phone can rest flat on the table."),
    ]
    for i, (tag, head, accent, body, note) in enumerate(steps):
        x = 0.55 + i * 4.18
        rect(s3, x, 1.45, 3.88, 3.85, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
        rect(s3, x, 1.45, 3.88, 0.10, fill_color=accent)
        textbox(s3, x + 0.22, 1.70, 3.44, 0.30, tag, size=10.5, color=accent, bold=True)
        textbox(s3, x + 0.22, 2.02, 3.44, 0.42, head, size=18, color=DARK, bold=True)
        textbox(s3, x + 0.22, 2.55, 3.44, 1.40, body, size=12, color=SLATE)
        rect(s3, x + 0.22, 4.05, 3.44, 1.02, fill_color=LIGHT_BG, line_color=BORDER, line_pt=0.8, rounded=True)
        textbox(s3, x + 0.34, 4.18, 3.20, 0.80, note, size=10.8, color=DARK)

    rect(s3, 0.55, 5.54, 12.23, 1.12, fill_color=TEAL_SOFT, line_color=TEAL, line_pt=1.0, rounded=True)
    textbox(s3, 0.80, 5.66, 11.73, 0.32, "Why Lip-Gated Lock + Identity Guard Work Together", size=14, color=TEAL_DARK, bold=True)
    textbox(s3, 0.80, 6.00, 11.73, 0.54,
            "Benchmarks revealed two real failure modes: (1) 0 dB overlap during enrollment flips to the wrong speaker (2/8 pairs), and (2) when the target stops, another voice can leak (2/8 same-gender pairs). Lip gating keeps enrollment >= +5 dB dominant, and the ECAPA guard mutes leaks with 20 ms fade-out.",
            size=11.3, color=DARK)

    # ---------- SLIDE 4: ARCHITECTURE & HARDWARE ----------
    s4 = prs.slides.add_slide(blank)
    chrome(s4, "03 / Android Architecture & Hardware", "Every subsystem runs locally on a standard Android phone", 4)

    blocks = [
        (0.55, 1.40, TEAL, "CAMERA (CAMERAX + ML KIT)", "Short-lived Visual Lock Only", [
            ("Active only ~3 s:", "Detects faces and tracks lip aperture/motion during Lock."),
            ("Prevents cross-talk:", "Accepts audio only when TARGET_ALONE & RMS >= 0.005."),
            ("Privacy guarantee:", "unbindAll() turns the camera OFF before Listen starts."),
        ]),
        (6.83, 1.40, TEAL_DARK, "VOICE / AUDIO HARDWARE (OBOE C++)", "Low-Latency Full-Duplex Native Path", [
            ("Built-in mic capture:", "48 kHz mono float via Android Oboe (AAudio low-latency)."),
            ("Lock-free off-thread DSP:", "15-tap FIR 48→16 kHz decimation & linear upsampling off the audio callback thread."),
            ("Wired safety default:", "Detects wired/USB-C earphones; mutes output if unplugged to prevent feedback; 20 ms Focus/Bypass crossfade."),
        ]),
        (0.55, 4.12, DARK, "SENSORS & FORM FACTOR", "Zero Extra Hardware Required", [
            ("No custom wearables:", "Works with standard wired/USB-C earphones and built-in mic."),
            ("Orientation independent:", "Tracking is acoustic after enrollment—no continuous IMU/camera lock needed."),
            ("Table-friendly:", "Set phone flat on a café table or desk during conversation."),
        ]),
        (6.83, 4.12, AMBER, "ON-DEVICE AI (100% LOCAL, CPU)", "3 Integrated Components, Zero Cloud", [
            ("Lip-activity gating:", "ML Kit contour + landmark fallback filters enrollment frames."),
            ("VoxLock int8 (~74 MiB):", "27M-param target speaker extractor via sherpa-onnx 2.0.4 (40 ms chunks, CPU provider)."),
            ("ECAPA-TDNN Guard (83.5 MB):", "C++ Fbank(80) JNI + ONNX Runtime; 1.5 s window, 0.5 s hop, 3-win median (mute <0.21, unmute >=0.26)."),
        ]),
    ]
    for x, y, accent, tag, head, bullets in blocks:
        rect(s4, x, y, 5.95, 2.50, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
        rect(s4, x, y, 0.10, 2.50, fill_color=accent)
        textbox(s4, x + 0.25, y + 0.15, 5.50, 0.28, tag, size=10, color=accent if accent != AMBER else RGBColor(0xB4, 0x53, 0x09), bold=True)
        textbox(s4, x + 0.25, y + 0.42, 5.50, 0.36, head, size=15.5, color=DARK, bold=True)
        rich_bullets(s4, x + 0.25, y + 0.85, 5.50, 1.55, bullets, size=11.0, color=SLATE, space_after=6)

    # ---------- SLIDE 5: FEASIBILITY BENCHMARKS ----------
    s5 = prs.slides.add_slide(blank)
    chrome(s5, "04 / Feasibility Results (8 Speaker Pairs, 16 Speakers)", "Measured +12.90 dB cleaner speech & pinpointed the 0 dB enrollment limit", 5)

    sep_chart = os.path.join(ASSETS, "chart_separation.png")
    if os.path.exists(sep_chart):
        rect(s5, 0.55, 1.38, 8.20, 4.92, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
        add_pic_fit(s5, sep_chart, 0.65, 1.48, 8.00, 4.72)

    right_cards = [
        ("+12.90 dB", TEAL, "Median SI-SDR Gain (Clean Lock)", "Range +7.49 to +15.97 dB (+15.06 dB cross-gender, +9.40 dB same-gender)."),
        ("8 / 8 Locked", TEAL_DARK, "Noisy Enrollment (>= +5 dB SNR)", "+10 dB sample: +13.33 dB (8/8). +5 dB sample: +13.29 dB (8/8)."),
        ("6 / 8 at 0 dB", RED, "Why Lip Gating Is Essential", "At equal-volume 0 dB sample, FM1 & FM2 flipped onto the wrong speaker—proving target must stay >= +5 dB."),
    ]
    for i, (big, col, sub, desc) in enumerate(right_cards):
        y = 1.38 + i * 1.68
        rect(s5, 9.00, y, 3.78, 1.52, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
        rect(s5, 9.00, y, 0.09, 1.52, fill_color=col)
        textbox(s5, 9.22, y + 0.14, 3.40, 0.44, big, size=22, color=col, bold=True)
        textbox(s5, 9.22, y + 0.58, 3.40, 0.30, sub, size=11.5, color=DARK, bold=True)
        textbox(s5, 9.22, y + 0.88, 3.40, 0.56, desc, size=10.2, color=SLATE)

    textbox(s5, 0.55, 6.45, 12.23, 0.35,
            "Source: feasibility/VOXLOCK_RESULTS.md (LibriSpeech test-clean, 8 distinct pairs, 0 dB mix, int8, 40 ms chunks, laptop CPU). Enrollment & scored test audio are strictly disjoint.",
            size=9.8, color=MUTED)

    # ---------- SLIDE 6: PARITY, GUARD & LATENCY ----------
    s6 = prs.slides.add_slide(blank)
    chrome(s6, "05 / Runtime Parity, Identity Guard & Speed", "Python ↔ sherpa-onnx matches at 46–55 dB; Guard catches real turn leaks", 6)

    lat_chart = os.path.join(ASSETS, "chart_latency.png")
    if os.path.exists(lat_chart):
        rect(s6, 0.55, 1.38, 6.60, 4.70, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
        add_pic_fit(s6, lat_chart, 0.65, 1.48, 6.40, 4.50)

    rect(s6, 7.40, 1.38, 5.38, 2.55, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    rect(s6, 7.40, 1.38, 5.38, 0.08, fill_color=TEAL)
    textbox(s6, 7.64, 1.58, 4.90, 0.36, "Turn-Taking & ECAPA Identity Guard", size=15.5, color=DARK, bold=True)
    rich_bullets(s6, 7.64, 2.00, 4.90, 1.85, [
        ("After overlap (8/8):", "Interferer muted −47.41 dB median when target stops."),
        ("Clean turn-taking (6/8):", "Target kept at +31.71 dB SI-SDR; next talker muted −47.25 dB. 2/8 same-gender leaks (FF1, MM1) motivated the Guard."),
        ("Exact ONNX Guard trace:", "On MM1_turns_B, cosine drops from 0.66 → 0.14; 3-window median crosses 0.21 at t = 10.0 s and mutes (0.0% false mutes, 8.2% missed windows offline)."),
    ], size=10.8, color=SLATE, space_after=6)

    rect(s6, 7.40, 4.10, 5.38, 1.98, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    rect(s6, 7.40, 4.10, 5.38, 0.08, fill_color=TEAL_DARK)
    textbox(s6, 7.64, 4.30, 4.90, 0.36, "Runtime Parity & Honest Limits", size=15.5, color=DARK, bold=True)
    rich_bullets(s6, 7.64, 4.70, 4.90, 1.30, [
        ("sherpa-onnx C++/JNI parity:", "+45.7 to +52.6 dB SI-SDR vs Python (4 pairs); +55.5 dB vs golden (FM1_int8)."),
        ("Laptop != Phone:", "Ryzen 9 CPU runs 40 ms chunks at 20.4 ms p50 (RTF 0.51). Physical phone ARM64 latency is measured next via Phone Lab."),
    ], size=10.8, color=SLATE, space_after=6)

    textbox(s6, 0.55, 6.26, 12.23, 0.45,
            "Estimated mouth-to-ear latency: 24 ms algorithmic hold-back + 40 ms chunk + per-chunk compute + Android Oboe round-trip (~84 ms + device I/O on laptop CPU baseline). Dry LibriSpeech tests only so far; real-room acoustics tested next.",
            size=10.2, color=MUTED)

    # ---------- SLIDE 7: WORKING ANDROID PROTOTYPE (NEW!) ----------
    s7 = prs.slides.add_slide(blank)
    chrome(s7, "06 / Working Android Prototype (Round 2)", "Real Kotlin + C++ Oboe + sherpa-onnx APK running on Android 16", 7)

    look_shot = os.path.join(SUB, "emu_1_look_fixed.png")
    if not os.path.exists(look_shot):
        look_shot = os.path.join(SUB, "emu_1_look.png")
    bench_shot = os.path.join(SUB, "emu_3_bench_fixed.png")
    if not os.path.exists(bench_shot):
        bench_shot = os.path.join(SUB, "emu_3_bench.png")

    # Phone screenshot 1: LOOK
    if os.path.exists(look_shot):
        rect(s7, 0.55, 1.38, 2.58, 5.05, fill_color=DARK, line_color=TEAL_DARK, line_pt=1.8, rounded=True)
        add_pic_fit(s7, look_shot, 0.65, 1.48, 2.38, 4.85)
        textbox(s7, 0.55, 6.48, 2.58, 0.32, "1. LOOK Screen (CameraX + ML Kit)", size=9.8, color=DARK, bold=True, align=PP_ALIGN.CENTER)

    # Phone screenshot 2: Phone Lab Benchmark
    if os.path.exists(bench_shot):
        rect(s7, 3.35, 1.38, 2.58, 5.05, fill_color=DARK, line_color=TEAL_DARK, line_pt=1.8, rounded=True)
        add_pic_fit(s7, bench_shot, 3.45, 1.48, 2.38, 4.85)
        textbox(s7, 3.35, 6.48, 2.58, 0.32, "2. Phone Lab (Parity PASS)", size=9.8, color=DARK, bold=True, align=PP_ALIGN.CENTER)

    # Right side: Live Emulator Verification + Round 2 Fixes
    rect(s7, 6.22, 1.38, 6.56, 2.68, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    rect(s7, 6.22, 1.38, 6.56, 0.08, fill_color=TEAL)
    textbox(s7, 6.48, 1.56, 6.04, 0.36, "Verified Inside Android 16 Emulator (API 36.1)", size=15.5, color=DARK, bold=True)
    rich_bullets(s7, 6.48, 1.98, 6.04, 1.95, [
        ("Oboe AAudio Full-Duplex:", "48 kHz mono float; in 768 fr / out 960 fr (~36 ms burst I/O), ovf=0, und=0."),
        ("VoxLock Golden Parity:", "1T: 53.18 dB | 2T: 53.64 dB | 4T: 53.08 dB vs FM1 golden (bar >= 30 dB: PASS)."),
        ("ECAPA C++ Fbank + ONNX:", "cos(target) = 0.685 vs cos(interferer) = 0.032 (0.653 gap); verified on Android."),
        ("Honesty note:", "Emulator x86_64 CPU RTF was 1.28–1.65x (virtualized CPU); physical phone arm64 timing is pending."),
    ], size=11.0, color=SLATE, space_after=6)

    rect(s7, 6.22, 4.24, 6.56, 2.19, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    rect(s7, 6.22, 4.24, 6.56, 0.08, fill_color=AMBER)
    textbox(s7, 6.48, 4.42, 6.04, 0.36, "Round 2 Engineering Fixes & Tests", size=15.5, color=DARK, bold=True)
    rich_bullets(s7, 6.48, 4.82, 6.04, 1.50, [
        ("Android 15/16 UI & lifecycle:", "Added WindowInsets edge-to-edge padding + onStart()/onStop() Oboe cleanup."),
        ("State & guard correctness:", "Phone Lab restores active voiceprint & restarts LISTEN; ECAPA waits for full 1.5 s buffer; independent A/B ring capture."),
        ("Build & unit tests:", "arm64-v8a debug APK built (218 MiB w/ bundled models) + 4/4 JVM tests PASS."),
    ], size=10.8, color=SLATE, space_after=5)

    textbox(s7, 6.22, 6.48, 6.56, 0.32, "Optional -PincludeX86_64=true flag enables emulator testing; default APK targets arm64-v8a phones.", size=9.2, color=MUTED)

    # ---------- SLIDE 8: OPEN STACK, DELIVERABLES & NEXT STEPS ----------
    s8 = prs.slides.add_slide(blank)
    chrome(s8, "07 / Deliverables, Open Stack & Next Steps", "100% Apache-2.0 stack with a clear path to physical-device tuning", 8)

    # Top row: 4 Deliverable cards
    delivs = [
        ("WORKING APK", "MuteIRL-round2-arm64.apk", "Offline models bundled; installs directly on Android 8+ arm64 phones; built-in Phone Lab."),
        ("DEMO VIDEO", "Real Audio + App Proof", "A/B playback of FM1, MM2, 0 vs +5 dB enrollment, MM1 Guard trace, + Android 16 screenshots."),
        ("CODE REPO", "Adityag476/MuteIRL", "Kotlin + C++ Oboe + CameraX + ML Kit + feasibility scripts, JSON results & golden manifest."),
        ("TESTED & HONEST", "4/4 Unit Tests + Parity", "Zero fabricated phone claims; emulator vs laptop numbers clearly separated & reproducible."),
    ]
    for i, (tag, head, desc) in enumerate(delivs):
        x = 0.55 + i * 3.12
        rect(s8, x, 1.40, 2.88, 1.78, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
        rect(s8, x, 1.40, 2.88, 0.08, fill_color=TEAL if i % 2 == 0 else TEAL_DARK)
        textbox(s8, x + 0.16, 1.58, 2.56, 0.26, tag, size=9.5, color=TEAL_DARK, bold=True)
        textbox(s8, x + 0.16, 1.84, 2.56, 0.36, head, size=12.5, color=DARK, bold=True)
        textbox(s8, x + 0.16, 2.24, 2.56, 0.80, desc, size=10.2, color=SLATE)

    # Middle: Open Source Stack table cards
    rect(s8, 0.55, 3.45, 12.23, 1.62, fill_color=DARK, rounded=True)
    textbox(s8, 0.82, 3.60, 11.7, 0.34, "Verified Open-Source Stack (Commercial & Hackathon Friendly — No Non-Commercial Weights)", size=13, color=TEAL, bold=True)
    cols = [
        ("Target Speaker Extraction", "VoxLock v1.3.1 (Apache-2.0)\nenroll.onnx 21.0 MB + chunk_int8.onnx 56.6 MB"),
        ("Speaker Identity Guard", "ECAPA-TDNN ONNX (Apache-2.0)\npenta2himajin/ecapa-tdnn-onnx (83.5 MB)"),
        ("Runtime & Low-Latency Audio", "sherpa-onnx 2.0.4 (Apache-2.0) +\nGoogle Oboe 1.9.3 (48 kHz AAudio)"),
    ]
    for i, (k, v) in enumerate(cols):
        cx = 0.82 + i * 3.95
        textbox(s8, cx, 4.02, 3.70, 0.28, k, size=11.5, color=WHITE, bold=True)
        textbox(s8, cx, 4.30, 3.70, 0.62, v, size=10.3, color=LIGHT_SLATE)

    # Bottom: Honest Next Steps
    rect(s8, 0.55, 5.28, 12.23, 1.38, fill_color=TEAL_SOFT, line_color=TEAL, line_pt=1.0, rounded=True)
    textbox(s8, 0.82, 5.42, 11.7, 0.32, "Next Milestones (After Round 2)", size=13.5, color=TEAL_DARK, bold=True)
    textbox(s8, 0.82, 5.76, 11.7, 0.78,
            "1) Run Phone Lab on physical Snapdragon / iQOO device with wired earphones to log real ARM64 CPU p50/p95 & Oboe round-trip latency.   "
            "2) Record real-room 1–2 m café & lecture-hall test pairs to retune lip-motion and ECAPA guard thresholds.   "
            "3) Benchmark QNN / NNAPI NPU execution provider alongside CPU (current prototype runs provider=\"cpu\").   "
            "4) Optional: replace temp enrollment WAV with sherpa-onnx C API in-memory SetVoiceSample() shim.",
            size=10.9, color=DARK)

    prs.save(OUT_PPTX)
    print(f"Saved {OUT_PPTX} ({len(prs.slides)} slides, {os.path.getsize(OUT_PPTX)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
