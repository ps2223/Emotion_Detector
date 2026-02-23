import streamlit as st
from fer import FER
import numpy as np
import cv2
import pandas as pd
from collections import deque
import os
import time
from datetime import datetime
import plotly.graph_objects as go

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Detection AI",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29, #302b63, #24243e);
}
[data-testid="stSidebar"] * { color: #e0e0ff !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #a78bfa !important; }

.main { background: #0d0d1a; }
.block-container { padding-top: 1rem; padding-bottom: 2rem; }

.hero {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(102,126,234,0.4);
}
.hero h1 { font-size: 2.2rem; font-weight: 700; color: #fff; margin: 0; }
.hero p  { color: rgba(255,255,255,0.8); margin: 0.3rem 0 0; font-size: 0.95rem; }

.metric-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid rgba(167,139,250,0.2);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    margin-bottom: .5rem;
}
.metric-card .label { font-size: 0.7rem; color: #8888aa; text-transform: uppercase; letter-spacing: .08em; }
.metric-card .value { font-size: 1.9rem; font-weight: 700; color: #a78bfa; }
.metric-card .sub   { font-size: 0.75rem; color: #6666aa; margin-top: 2px; }

.section-header {
    display: flex; align-items: center; gap: .6rem;
    font-size: 1rem; font-weight: 600;
    color: #c4b5fd;
    border-left: 3px solid #7c3aed;
    padding-left: .75rem;
    margin: 1.2rem 0 .6rem;
}

.alert-box {
    background: rgba(239,68,68,0.15);
    border: 1px solid rgba(239,68,68,0.5);
    border-radius: 10px;
    padding: .75rem 1rem;
    color: #fca5a5;
    font-weight: 500;
    margin-top: .5rem;
}

.snapshot-title {
    font-size: .7rem; color: #8888aa;
    text-align: center; margin-top: .2rem;
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0d0d1a; }
::-webkit-scrollbar-thumb { background: #7c3aed; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
EMOTION_COLORS = {
    "angry":    "#ef4444",
    "disgust":  "#84cc16",
    "fear":     "#f97316",
    "happy":    "#facc15",
    "sad":      "#60a5fa",
    "surprise": "#c084fc",
    "neutral":  "#94a3b8",
}
EMOTION_EMOJI = {
    "angry": "😡", "disgust": "🤢", "fear": "😨",
    "happy": "😄", "sad": "😢", "surprise": "😲", "neutral": "😐",
}
MAX_LOG = 50
os.makedirs("snapshots", exist_ok=True)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for key, default in [
    ("logs", deque(maxlen=MAX_LOG)),
    ("history", {}),
    ("total_faces", 0),
    ("session_start", datetime.now()),
    ("snapshot_paths", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")
    st.markdown("### 📸 Capture")
    save_snapshots = st.toggle("Save Face Snapshots", value=True)
    show_landmarks = st.toggle("Annotate Frame", value=True)

    st.markdown("### 🚨 Alerts")
    alert_enabled   = st.toggle("Enable Emotion Alerts", value=True)
    alert_emotion   = st.selectbox("Alert Emotion", list(EMOTION_COLORS.keys()), index=4)
    alert_threshold = st.slider("Confidence Threshold", 0.5, 1.0, 0.8, 0.05)

    st.markdown("### 🧠 Model")
    use_mtcnn = st.toggle("Use MTCNN (stricter, fewer detections)", value=False)
    st.markdown("### 🎚️ Sensitivity")
    min_conf = st.slider("Min Detection Confidence", 0.0, 0.9, 0.2, 0.05,
        help="Lower = detects more faces & emotions but may include noise")

    st.markdown("---")
    if st.button("🗑️ Clear Session Data", use_container_width=True):
        st.session_state.logs = deque(maxlen=MAX_LOG)
        st.session_state.history = {}
        st.session_state.total_faces = 0
        st.session_state.snapshot_paths = []
        st.session_state.session_start = datetime.now()
        st.rerun()

    st.markdown("---")
    elapsed = datetime.now() - st.session_state.session_start
    mins, secs = divmod(int(elapsed.total_seconds()), 60)
    st.markdown(f"**Session duration:** `{mins:02d}:{secs:02d}`")
    st.markdown(f"**Snapshots saved:** `{len(st.session_state.snapshot_paths)}`")

# ─────────────────────────────────────────────
# DETECTOR
# ─────────────────────────────────────────────
@st.cache_resource
def load_detector(mtcnn):
    return FER(mtcnn=mtcnn)

detector = load_detector(use_mtcnn)

# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🎭 Emotion Detection AI</h1>
  <p>Real-time facial emotion analysis · Powered by FER + MTCNN</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CAMERA + STATS
# ─────────────────────────────────────────────
cam_col, info_col = st.columns([1.6, 1], gap="large")

with cam_col:
    st.markdown('<div class="section-header">📷 Camera Feed</div>', unsafe_allow_html=True)
    img_file = st.camera_input("", label_visibility="collapsed")

with info_col:
    st.markdown('<div class="section-header">📊 Live Stats</div>', unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    s3, s4 = st.columns(2)
    ph_faces  = s1.empty()
    ph_caps   = s2.empty()
    ph_emo    = s3.empty()
    ph_conf   = s4.empty()
    ph_alerts = info_col.empty()

def render_stat(ph, label, value, sub=""):
    ph.markdown(f"""
    <div class="metric-card">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
      <div class="sub">{sub}</div>
    </div>""", unsafe_allow_html=True)

render_stat(ph_faces, "Faces Detected", st.session_state.total_faces, "this session")
render_stat(ph_caps,  "Log Entries",    len(list(st.session_state.logs)), "captured")
render_stat(ph_emo,   "Top Emotion",    "—", "awaiting photo")
render_stat(ph_conf,  "Confidence",     "—", "awaiting photo")

# ─────────────────────────────────────────────
# PROCESS
# ─────────────────────────────────────────────
if img_file:
    bytes_data = np.frombuffer(img_file.read(), np.uint8)
    frame      = cv2.imdecode(bytes_data, cv2.IMREAD_COLOR)
    frame      = cv2.flip(frame, 1)
    results    = detector.detect_emotions(frame)

    alerts = []
    top_dominant, top_conf = "—", 0.0

    for i, face in enumerate(results):
        x, y, w, h = face["box"]
        emotions   = face["emotions"]
        # Boost sensitivity: amplify scores so subtle expressions are more visible
        import math
        def softmax_boost(scores, temperature=0.5):
            exp_scores = {k: math.exp(v / temperature) for k, v in scores.items()}
            total = sum(exp_scores.values())
            return {k: v / total for k, v in exp_scores.items()}
        emotions = softmax_boost(emotions)
        dominant   = max(emotions, key=emotions.get)
        conf       = emotions[dominant]

        if conf > top_conf:
            top_dominant, top_conf = dominant, conf

        if show_landmarks:
            hex_c = EMOTION_COLORS[dominant].lstrip("#")
            bgr   = tuple(int(hex_c[j*2:(j+1)*2], 16) for j in (2,1,0))
            cv2.rectangle(frame, (x, y), (x+w, y+h), bgr, 2)
            label = f"{dominant.capitalize()} {conf:.0%}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (x, y-lh-14), (x+lw+8, y), bgr, -1)
            cv2.putText(frame, label, (x+4, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

        log = {"Time": datetime.now().strftime("%H:%M:%S"), "Face": i,
               "Dominant": dominant, "Confidence": f"{conf:.1%}", **emotions}
        st.session_state.logs.append(log)
        st.session_state.total_faces += 1

        if i not in st.session_state.history:
            st.session_state.history[i] = {e: deque(maxlen=MAX_LOG) for e in emotions}
        for k, v in emotions.items():
            st.session_state.history[i][k].append(v)

        if save_snapshots:
            ts   = int(time.time() * 1000)
            crop = frame[max(0,y):y+h, max(0,x):x+w]
            if crop.size > 0:
                path = f"snapshots/face_{i}_{ts}.png"
                cv2.imwrite(path, crop)
                st.session_state.snapshot_paths.append((path, dominant, conf))

        if alert_enabled and dominant == alert_emotion and conf >= alert_threshold:
            alerts.append((i, dominant, conf))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with cam_col:
        st.image(rgb, width=650)

    render_stat(ph_faces, "Faces Detected", st.session_state.total_faces, "this session")
    render_stat(ph_caps,  "Log Entries",    len(list(st.session_state.logs)), "captured")
    render_stat(ph_emo,   "Top Emotion",    f"{EMOTION_EMOJI.get(top_dominant,'')} {top_dominant.capitalize()}", "dominant")
    render_stat(ph_conf,  "Confidence",     f"{top_conf:.0%}", "of dominant")

    if alerts:
        alert_html = "".join([
            f'<div class="alert-box">⚠️ <strong>Alert:</strong> Face {fi} shows <strong>{em}</strong> at {co:.0%} confidence!</div>'
            for fi, em, co in alerts
        ])
        ph_alerts.markdown(alert_html, unsafe_allow_html=True)

else:
    with cam_col:
        st.info("👆 Click the camera button to capture a photo for analysis.")

# ─────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────
if len(st.session_state.logs) > 0:
    df          = pd.DataFrame(list(st.session_state.logs))
    emotion_cols = list(EMOTION_COLORS.keys())
    emotion_df  = df[[c for c in emotion_cols if c in df.columns]].astype(float)

    st.markdown("---")

    # ── Bar + Radar ──
    bar_col, radar_col = st.columns([1.2, 1], gap="large")

    with bar_col:
        st.markdown('<div class="section-header">📊 Average Emotion Levels</div>', unsafe_allow_html=True)
        avg = emotion_df.mean()
        fig_bar = go.Figure(go.Bar(
            x=avg.index.str.capitalize(), y=avg.values,
            marker_color=[EMOTION_COLORS[e] for e in avg.index],
            text=[f"{v:.1%}" for v in avg.values],
            textposition="outside",
        ))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c4b5fd", family="Inter"),
            yaxis=dict(range=[0, 1.1], gridcolor="rgba(255,255,255,0.05)", tickformat=".0%"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            margin=dict(t=10, b=10, l=10, r=10), height=280, showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with radar_col:
        st.markdown('<div class="section-header">🕸️ Emotion Radar</div>', unsafe_allow_html=True)
        avg  = emotion_df.mean()
        cats = list(avg.index) + [avg.index[0]]
        vals = list(avg.values) + [avg.values[0]]
        fig_radar = go.Figure(go.Scatterpolar(
            r=vals, theta=[c.capitalize() for c in cats],
            fill="toself",
            fillcolor="rgba(124,58,237,0.25)",
            line=dict(color="#a78bfa", width=2),
        ))
        fig_radar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,1], gridcolor="rgba(255,255,255,0.1)",
                                tickfont=dict(color="#888")),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.1)", tickfont=dict(color="#c4b5fd")),
            ),
            font=dict(color="#c4b5fd", family="Inter"),
            margin=dict(t=20, b=20, l=20, r=20), height=280,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Trends ──
    st.markdown('<div class="section-header">📈 Emotion Trends Over Captures</div>', unsafe_allow_html=True)
    n_faces = len(st.session_state.history)
    if n_faces > 0:
        trend_cols = st.columns(min(n_faces, 3))
        for idx, (fid, hist) in enumerate(st.session_state.history.items()):
            with trend_cols[idx % 3]:
                fig_line = go.Figure()
                for emotion, vals in hist.items():
                    vlist = list(vals)
                    if any(v > 0 for v in vlist):
                        fig_line.add_trace(go.Scatter(
                            y=vlist, mode="lines", name=emotion.capitalize(),
                            line=dict(color=EMOTION_COLORS.get(emotion, "#888"), width=2),
                        ))
                fig_line.update_layout(
                    title=dict(text=f"Face {fid}", font=dict(color="#c4b5fd", size=13)),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#888", family="Inter", size=10),
                    yaxis=dict(range=[0,1], gridcolor="rgba(255,255,255,0.05)", tickformat=".0%"),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Capture #"),
                    legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0)"),
                    margin=dict(t=30, b=20, l=10, r=10), height=220,
                )
                st.plotly_chart(fig_line, use_container_width=True)

    # ── Log + Pie ──
    table_col, pie_col = st.columns([1.5, 1], gap="large")

    with table_col:
        st.markdown('<div class="section-header">📋 Capture Log</div>', unsafe_allow_html=True)
        display_df = df[["Time", "Face", "Dominant", "Confidence"]].copy()
        st.dataframe(display_df, height=230)

    with pie_col:
        st.markdown('<div class="section-header">🥧 Emotion Distribution</div>', unsafe_allow_html=True)
        dom_counts = df["Dominant"].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=[c.capitalize() for c in dom_counts.index],
            values=dom_counts.values,
            marker_colors=[EMOTION_COLORS.get(e, "#888") for e in dom_counts.index],
            hole=0.45,
            textinfo="label+percent",
            textfont=dict(color="#fff", size=11),
        ))
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c4b5fd", family="Inter"),
            showlegend=False,
            margin=dict(t=10, b=10, l=10, r=10), height=250,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Snapshots ──
    if save_snapshots and st.session_state.snapshot_paths:
        st.markdown('<div class="section-header">🖼️ Recent Snapshots</div>', unsafe_allow_html=True)
        recent = st.session_state.snapshot_paths[-9:]
        snap_cols = st.columns(min(len(recent), 3))
        for idx, (path, emo, conf) in enumerate(recent):
            if os.path.exists(path):
                with snap_cols[idx % 3]:
                    st.image(path, width=200)
                    color = EMOTION_COLORS.get(emo, "#888")
                    st.markdown(
                        f'<p class="snapshot-title" style="color:{color}">'
                        f'{EMOTION_EMOJI.get(emo,"")} {emo.capitalize()} · {conf:.0%}</p>',
                        unsafe_allow_html=True
                    )