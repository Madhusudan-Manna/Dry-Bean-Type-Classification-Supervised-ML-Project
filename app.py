import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bean Classifier — Madhusudan Manna",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Space+Mono:wght@400;700&display=swap');

html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

.stApp {
    background: linear-gradient(160deg, #0b1f0f 0%, #061a0a 50%, #0d2210 100%);
    color: #d4f0dc;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d2210 0%, #081508 100%);
    border-right: 1px solid rgba(74,222,128,0.2);
}

.hero-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.6rem; font-weight: 800;
    background: linear-gradient(90deg, #4ade80, #86efac, #22d3ee);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; line-height: 1.15; margin-bottom: 0.3rem;
}
.hero-sub { font-size:0.9rem; color:#5a8a68; font-weight:400; letter-spacing:0.04em; }
.author-tag {
    font-family: 'Space Mono', monospace; font-size: 0.75rem; color: #4ade80;
    background: rgba(74,222,128,0.08); border: 1px solid rgba(74,222,128,0.25);
    border-radius: 50px; padding: 0.25rem 0.9rem; display: inline-block; margin-bottom: 1rem;
}

.kpi-card {
    background: linear-gradient(135deg, rgba(74,222,128,0.07), rgba(34,211,238,0.05));
    border: 1px solid rgba(74,222,128,0.22); border-radius: 14px;
    padding: 1.1rem 1.3rem; text-align: center; transition: border-color 0.3s;
}
.kpi-card:hover { border-color: rgba(74,222,128,0.5); }
.kpi-label { font-size:0.65rem; letter-spacing:0.13em; text-transform:uppercase; color:#5a8a68; margin-bottom:0.35rem; }
.kpi-value { font-family:'Plus Jakarta Sans',sans-serif; font-size:1.7rem; font-weight:800; color:#4ade80; }
.kpi-value.teal  { color:#22d3ee; }
.kpi-value.amber { color:#fbbf24; }
.kpi-value.pink  { color:#f472b6; }

.pred-box {
    background: linear-gradient(135deg, rgba(74,222,128,0.12), rgba(34,211,238,0.08));
    border: 2px solid rgba(74,222,128,0.45); border-radius: 18px;
    padding: 2rem 2.5rem; text-align: center; margin: 1.2rem 0;
}
.pred-label { font-size:0.72rem; letter-spacing:0.14em; text-transform:uppercase; color:#5a8a68; margin-bottom:0.4rem; }
.pred-class {
    font-family: 'Plus Jakarta Sans', sans-serif; font-size: 3rem; font-weight: 800;
    background: linear-gradient(90deg, #4ade80, #22d3ee);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.pred-conf { font-size:0.85rem; color:#5a8a68; margin-top:0.4rem; }

.section-hdr {
    font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.1rem; font-weight: 700;
    color: #86efac; margin-bottom: 0.9rem; display: flex; align-items: center; gap: 0.4rem;
}

div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #4ade80, #22d3ee);
    color: #061a0a; font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700; font-size: 0.95rem; padding: 0.7rem 1.5rem;
    border: none; border-radius: 10px; cursor: pointer;
    box-shadow: 0 0 20px rgba(74,222,128,0.35); transition: all 0.2s;
}
div.stButton > button:hover { box-shadow: 0 0 35px rgba(74,222,128,0.6); transform: translateY(-1px); }

.stTabs [data-baseweb="tab-list"] { background:rgba(255,255,255,0.02); border-radius:10px; padding:4px; gap:3px; }
.stTabs [data-baseweb="tab"] { background:transparent; color:#5a8a68; border-radius:7px; font-weight:500; }
.stTabs [aria-selected="true"] { background:rgba(74,222,128,0.15) !important; color:#4ade80 !important; }

.stSlider > div > div > div > div { background: #4ade80 !important; }
.stSelectbox > div > div {
    background:rgba(255,255,255,0.03) !important; border:1px solid rgba(74,222,128,0.2) !important;
    border-radius:8px !important; color:#d4f0dc !important;
}
.stNumberInput > div > div > input {
    background:rgba(255,255,255,0.03) !important; border:1px solid rgba(74,222,128,0.2) !important;
    border-radius:8px !important; color:#d4f0dc !important;
}
hr { border-color: rgba(74,222,128,0.1) !important; }
</style>
""", unsafe_allow_html=True)


# ─── Load Artifacts ───────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open('Manna.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    df = pd.read_excel('Dry_Beans_Dataset.xlsx')
    mc = pd.read_csv('model_comparison.csv')
    return df, mc

try:
    art        = load_artifacts()
    df, mc_df  = load_data()
    model      = art['model']
    scaler     = art['scaler']
    le         = art['label_encoder']
    feat_cols  = art['feature_cols']
    needs_scale= art['needs_scale']
    best_name  = art['best_model_name']
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.info("Ensure Manna.pkl, Dry_Beans_Dataset.xlsx and model_comparison.csv are in the same folder.")
    st.stop()

CLASSES = list(le.classes_)
BEAN_COLORS = {
    'SEKER':'#4ade80','BARBUNYA':'#f472b6','BOMBAY':'#fbbf24',
    'CALI':'#22d3ee','DERMASON':'#a78bfa','HOROZ':'#fb923c','SIRA':'#94a3b8'
}
PALETTE = list(BEAN_COLORS.values())

plt.rcParams.update({
    'figure.facecolor':'#0d2210','axes.facecolor':'#0f2a13',
    'axes.edgecolor':'#1a4023','axes.labelcolor':'#86efac',
    'text.color':'#86efac','xtick.color':'#5a8a68','ytick.color':'#5a8a68',
    'grid.color':'#1a4023','axes.spines.top':False,'axes.spines.right':False,
})

# ─── Session State for Prediction ─────────────────────────────────────────────
if 'prediction' not in st.session_state:
    st.session_state.prediction = None


# ─── Predict helper ───────────────────────────────────────────────────────────
def predict(inputs: dict):
    row = pd.DataFrame([inputs])

    # Compatibility with model artifacts created from the original notebook
    # The model artifact has a typo 'AspectRation' and lowercase 'roundness'.
    if 'AspectRatio' in row.columns and 'AspectRation' in feat_cols:
        row = row.rename(columns={'AspectRatio': 'AspectRation'})
    if 'Roundness' in row.columns and 'roundness' in feat_cols:
        row = row.rename(columns={'Roundness': 'roundness'})

    missing = [c for c in feat_cols if c not in row.columns]
    if missing:
        raise ValueError(f"Missing features in input for prediction: {missing}")

    row = row[feat_cols]
    if needs_scale:
        row_arr = scaler.transform(row)
    else:
        row_arr = row.values
    pred_enc = model.predict(row_arr)[0]
    pred_cls = le.inverse_transform([pred_enc])[0]
    proba = None
    if hasattr(model, 'predict_proba'):
        try:
            proba = model.predict_proba(row_arr)[0]
        except Exception:
            proba = None
    return pred_cls, proba


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — Inputs
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:0.8rem 0 0.5rem;'>
        <div style='font-size:2.2rem;'>🫘</div>
        <div style='font-family:Plus Jakarta Sans,sans-serif;font-size:1.1rem;font-weight:800;color:#4ade80;'>
            Bean Classifier
        </div>
        <div style='font-size:0.65rem;color:#5a8a68;letter-spacing:0.1em;text-transform:uppercase;margin-top:0.2rem;'>
            by Madhusudan Manna
        </div>
    </div>
    <hr/>
    """, unsafe_allow_html=True)

    st.markdown("### 📐 Bean Measurements")
    st.markdown("<div style='font-size:0.75rem;color:#5a8a68;margin-bottom:0.8rem;'>Enter physical measurements captured by camera</div>", unsafe_allow_html=True)

    area         = st.number_input("Area (px²)",        min_value=20000,  max_value=260000, value=53000,  step=500)
    perimeter    = st.number_input("Perimeter (px)",    min_value=500.0,  max_value=2000.0, value=855.0,  step=1.0)
    major_axis   = st.number_input("Major Axis Length", min_value=180.0,  max_value=740.0,  value=320.0,  step=1.0)
    minor_axis   = st.number_input("Minor Axis Length", min_value=100.0,  max_value=460.0,  value=200.0,  step=1.0)
    aspect_ratio = st.slider("Aspect Ratio",   min_value=1.0,  max_value=3.0,  value=1.5,  step=0.01)
    eccentricity = st.slider("Eccentricity",   min_value=0.3,  max_value=1.0,  value=0.75, step=0.001)
    convex_area  = st.number_input("Convex Area (px²)", min_value=20000,  max_value=265000, value=54000,  step=500)
    equiv_diam   = st.number_input("Equiv. Diameter",   min_value=160.0,  max_value=570.0,  value=260.0,  step=1.0)
    extent       = st.slider("Extent",     min_value=0.50, max_value=0.90, value=0.75,  step=0.001)
    solidity     = st.slider("Solidity",   min_value=0.97, max_value=1.0,  value=0.988, step=0.0001, format="%.4f")
    roundness    = st.slider("Roundness",  min_value=0.40, max_value=1.0,  value=0.78,  step=0.001)
    compactness  = st.slider("Compactness",min_value=0.50, max_value=1.0,  value=0.80,  step=0.001)
    sf1 = st.number_input("ShapeFactor1", min_value=0.002,  max_value=0.012,  value=0.006,  step=0.0001,  format="%.4f")
    sf2 = st.number_input("ShapeFactor2", min_value=0.0001, max_value=0.003,  value=0.001,  step=0.00001, format="%.5f")
    sf3 = st.slider("ShapeFactor3", min_value=0.40, max_value=1.0,  value=0.65,  step=0.001)
    sf4 = st.slider("ShapeFactor4", min_value=0.94, max_value=1.0,  value=0.995, step=0.0001, format="%.4f")

    inputs = {
        'Area': area, 'Perimeter': perimeter,
        'MajorAxisLength': major_axis, 'MinorAxisLength': minor_axis,
        'AspectRatio': aspect_ratio, 'Eccentricity': eccentricity,
        'ConvexArea': convex_area, 'EquivDiameter': equiv_diam,
        'Extent': extent, 'Solidity': solidity,
        'Roundness': roundness, 'Compactness': compactness,
        'ShapeFactor1': sf1, 'ShapeFactor2': sf2,
        'ShapeFactor3': sf3, 'ShapeFactor4': sf4
    }

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔍 Classify Bean")

    if predict_btn:
        with st.spinner("Classifying..."):
            st.session_state.prediction = predict(inputs)
        st.success("Prediction complete!")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### 🌿 Dataset Summary")
    cc = df['Class'].value_counts()
    for cls, cnt in cc.items():
        bc = BEAN_COLORS.get(cls, '#4ade80')
        st.markdown(f"""
        <div style='display:flex;justify-content:space-between;padding:0.28rem 0;
                    border-bottom:1px solid rgba(74,222,128,0.07);'>
            <span style='font-size:0.8rem;color:{bc};font-weight:600;'>{cls}</span>
            <span style='font-size:0.8rem;color:#5a8a68;'>{cnt:,}</span>
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div style='padding:1rem 0 1.5rem;'>
    <div class='author-tag'>👨‍🔬 Madhusudan Manna — Agri-Tech AI Project</div>
    <div class='hero-title'>Dry Bean Type<br>Classification AI</div>
    <div class='hero-sub'>7-class multiclass classification using physical morphological measurements from camera-based systems</div>
</div>
""", unsafe_allow_html=True)

# KPI row
k1,k2,k3,k4,k5 = st.columns(5)
kpis = [
    ("Best Model",    best_name.split()[0], ""),
    ("Test Accuracy", f"{mc_df.iloc[0]['Test Accuracy']*100:.1f}%", "teal"),
    ("Bean Classes",  "7", "amber"),
    ("Dataset Size",  f"{len(df):,}", "pink"),
    ("Features",      "16", "teal"),
]
for col,(label,val,cls) in zip([k1,k2,k3,k4,k5], kpis):
    col.markdown(f"""<div class='kpi-card'>
        <div class='kpi-label'>{label}</div>
        <div class='kpi-value {cls}'>{val}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Classifier", "📊 EDA & Insights", "🏆 Model Leaderboard", "📋 Dataset"])


# ════════════════════════════════════════════════════════════════
#  TAB 1 — CLASSIFIER
# ════════════════════════════════════════════════════════════════
with tab1:
    if st.session_state.prediction is not None:
        pred_cls, proba = st.session_state.prediction
        bc = BEAN_COLORS.get(pred_cls, '#4ade80')

        c_pred, c_info = st.columns([1, 1], gap="large")

        with c_pred:
            st.markdown("<div class='section-hdr'>🎯 Classification Result</div>", unsafe_allow_html=True)
            conf_str = ""
            if proba is not None:
                conf_val = proba[le.transform([pred_cls])[0]] * 100
                conf_str = f"Confidence: {conf_val:.1f}%"

            st.markdown(f"""
            <div class='pred-box'>
                <div class='pred-label'>Predicted Bean Class</div>
                <div class='pred-class' style='background:linear-gradient(90deg,{bc},{bc}cc);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    background-clip:text;'>{pred_cls}</div>
                <div class='pred-conf'>{conf_str}</div>
            </div>
            """, unsafe_allow_html=True)

            # Probability chart
            if proba is not None:
                st.markdown("<div class='section-hdr'>📊 Class Probabilities</div>", unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(6, 3.8))
                colors_bar = [BEAN_COLORS.get(c, '#4ade80') for c in le.classes_]
                bars = ax.barh(le.classes_, proba, color=colors_bar, edgecolor='none', height=0.55)
                ax.set_xlabel('Probability')
                ax.set_title('Prediction Confidence per Class', fontsize=11, fontweight='bold')
                ax.set_xlim(0, 1.1)
                for bar, val in zip(bars, proba):
                    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                            f'{val:.3f}', va='center', fontsize=9, color='#86efac')
                fig.tight_layout()
                st.pyplot(fig)
                plt.close()

        with c_info:
            st.markdown("<div class='section-hdr'>🫘 Bean Profile</div>", unsafe_allow_html=True)
            bean_desc = {
                'SEKER':    ('Small, rounded bean', 'High roundness & compactness', 'Sweet dessert bean'),
                'BARBUNYA': ('Medium speckled bean', 'Elongated, moderate compactness', 'Mediterranean cuisine'),
                'BOMBAY':   ('Large dark kidney bean', 'Distinctly high area & perimeter', 'Best separated morphologically'),
                'CALI':     ('Medium-large yellowish bean', 'Moderate aspect ratio', 'Turkish cuisine staple'),
                'DERMASON': ('Small cylindrical bean', 'Highest ShapeFactor1, lowest area', 'Most abundant in dataset'),
                'HOROZ':    ('Large hooked-shape bean', 'High eccentricity & major axis', 'Distinctly elongated shape'),
                'SIRA':     ('Medium yellowish bean', 'Similar to CALI but rounder', 'Commonly exported'),
            }
            shape, morph, use = bean_desc.get(pred_cls, ('—','—','—'))
            st.markdown(f"""
            <div style='background:rgba(74,222,128,0.06);border:1px solid rgba(74,222,128,0.2);
                        border-left:4px solid {bc};border-radius:12px;padding:1.2rem 1.5rem;margin-bottom:1rem;'>
                <div style='font-size:1.5rem;margin-bottom:0.4rem;'>🌿</div>
                <div style='font-size:1.1rem;font-weight:700;color:{bc};margin-bottom:0.6rem;'>{pred_cls} Bean</div>
                <div style='font-size:0.82rem;color:#86efac;line-height:1.8;'>
                    <b>Shape:</b> {shape}<br>
                    <b>Morphology:</b> {morph}<br>
                    <b>Usage:</b> {use}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Input summary table
            st.markdown("<div class='section-hdr'>📐 Input Summary</div>", unsafe_allow_html=True)
            disp = {
                'Area': f"{area:,} px²", 'Perimeter': f"{perimeter:.1f} px",
                'Major Axis': f"{major_axis:.1f}", 'Minor Axis': f"{minor_axis:.1f}",
                'Aspect Ratio': f"{aspect_ratio:.3f}", 'Eccentricity': f"{eccentricity:.3f}",
                'Roundness': f"{roundness:.3f}", 'Compactness': f"{compactness:.3f}",
                'Solidity': f"{solidity:.4f}", 'Extent': f"{extent:.3f}",
            }
            for k, v in disp.items():
                st.markdown(f"""
                <div style='display:flex;justify-content:space-between;padding:0.3rem 0;
                            border-bottom:1px solid rgba(74,222,128,0.06);'>
                    <span style='font-size:0.8rem;color:#5a8a68;'>{k}</span>
                    <span style='font-size:0.8rem;font-weight:500;color:#86efac;'>{v}</span>
                </div>""", unsafe_allow_html=True)

        # Percentile comparison
        st.markdown("<hr><div class='section-hdr'>📈 Feature Comparison vs Dataset Average</div>", unsafe_allow_html=True)
        compare_feats = ['Area', 'Perimeter', 'MajorAxisLength', 'roundness', 'Compactness', 'Eccentricity']
        user_vals = [inputs.get(f, 0) for f in compare_feats]
        ds_means  = [df[f].mean() for f in compare_feats]
        ds_stds   = [df[f].std() for f in compare_feats]
        user_z    = [(u - m) / s for u, m, s in zip(user_vals, ds_means, ds_stds)]

        fig, ax = plt.subplots(figsize=(10, 3.5))
        colors_z = ['#4ade80' if z > 0 else '#f472b6' for z in user_z]
        bars = ax.bar(compare_feats, user_z, color=colors_z, edgecolor='none', alpha=0.85)
        ax.axhline(0, color='#5a8a68', lw=1.2, linestyle='--')
        ax.set_title('Your Input vs Dataset Mean (Z-Score)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Z-Score (std deviations from mean)')
        for bar, val in zip(bars, user_z):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + (0.05 if val >= 0 else -0.15),
                    f'{val:+.2f}', ha='center', fontsize=9, color='#86efac')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()
    else:
        st.info("👆 Enter the bean measurements in the sidebar and click '🔍 Classify Bean' to get started!")


# ════════════════════════════════════════════════════════════════
#  TAB 2 — EDA
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-hdr'>📊 Exploratory Data Analysis</div>", unsafe_allow_html=True)

    e1, e2 = st.columns(2)
    with e1:
        cc = df['Class'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(cc.index, cc.values,
                      color=[BEAN_COLORS.get(c,'#4ade80') for c in cc.index], edgecolor='none')
        ax.set_title('Class Distribution', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count')
        ax.tick_params(axis='x', rotation=30)
        for bar, val in zip(bars, cc.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+20,
                    str(val), ha='center', fontsize=9, color='#86efac', fontweight='bold')
        fig.tight_layout(); st.pyplot(fig); plt.close()

    with e2:
        sel = st.selectbox("Select Feature", options=feat_cols, index=0)
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, cls in enumerate(CLASSES):
            vals = df[df['Class']==cls][sel].values
            ax.hist(vals, bins=30, alpha=0.6, color=PALETTE[i], label=cls, edgecolor='none')
        ax.set_title(f'{sel} Distribution by Class', fontsize=12, fontweight='bold')
        ax.set_xlabel(sel); ax.set_ylabel('Frequency')
        ax.legend(fontsize=8, facecolor='#0d2210', edgecolor='#1a4023', labelcolor='#86efac')
        fig.tight_layout(); st.pyplot(fig); plt.close()

    e3, e4 = st.columns(2)
    with e3:
        fig, ax = plt.subplots(figsize=(7, 6))
        corr = df[feat_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', cmap='YlGn',
                    ax=ax, linewidths=0.3, annot_kws={'size':6})
        ax.set_title('Feature Correlation Heatmap', fontsize=11, fontweight='bold')
        fig.tight_layout(); st.pyplot(fig); plt.close()

    with e4:
        shape_feats = ['roundness','Compactness','Eccentricity','Solidity','Extent']
        feat_means  = df.groupby('Class')[shape_feats].mean()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(shape_feats)); w = 0.1
        for i, (cls, row) in enumerate(feat_means.iterrows()):
            ax.bar(x + i*w, row.values, w, label=cls,
                   color=BEAN_COLORS.get(cls,'#4ade80'), alpha=0.85, edgecolor='none')
        ax.set_xticks(x + w*3)
        ax.set_xticklabels(shape_feats, rotation=15, fontsize=9)
        ax.set_title('Shape Metrics by Class', fontsize=11, fontweight='bold')
        ax.legend(fontsize=7, facecolor='#0d2210', edgecolor='#1a4023', labelcolor='#86efac', ncol=2)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # Boxplots for selected feature across classes
    st.markdown("<div class='section-hdr'>📦 Boxplot by Class</div>", unsafe_allow_html=True)
    sel_box = st.selectbox("Feature for Boxplot", options=feat_cols, index=1, key='box_sel')
    fig, ax = plt.subplots(figsize=(10, 4))
    data_per_class = [df[df['Class']==cls][sel_box].values for cls in CLASSES]
    bp = ax.boxplot(data_per_class, patch_artist=True, tick_labels=CLASSES,
                    medianprops=dict(color='white', lw=2))
    for patch, color in zip(bp['boxes'], PALETTE):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    for el in bp['whiskers']+bp['caps']: el.set_color('#5a8a68')
    for fl in bp['fliers']: fl.set_markeredgecolor('#5a8a68')
    ax.set_title(f'{sel_box} Distribution per Bean Class', fontsize=11, fontweight='bold')
    ax.set_xlabel('Bean Class'); ax.set_ylabel(sel_box)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    # Insights
    st.markdown("<div class='section-hdr'>💡 Key EDA Insights</div>", unsafe_allow_html=True)
    ins_data = [
        ("🌱 Class Imbalance",   f"DERMASON ({df[df.Class=='DERMASON'].shape[0]:,}) vs BOMBAY ({df[df.Class=='BOMBAY'].shape[0]}) — 6.8× imbalance; requires treatment"),
        ("📐 High Correlation",  "Area, Perimeter & ConvexArea share r > 0.98 — multicollinearity is present across size features"),
        ("🔵 BOMBAY Distinct",   "BOMBAY beans are morphologically unique — near-perfect recall across all classifiers"),
        ("🎯 Top Predictors",    "ShapeFactor3, Compactness & Roundness provide the most class-discriminating signal"),
    ]
    ic1,ic2,ic3,ic4 = st.columns(4)
    for col,(title,text) in zip([ic1,ic2,ic3,ic4], ins_data):
        col.markdown(f"""<div class='kpi-card' style='text-align:left;height:135px;'>
            <div style='font-weight:700;color:#4ade80;font-size:0.82rem;margin-bottom:0.5rem;'>{title}</div>
            <div style='font-size:0.76rem;color:#5a8a68;line-height:1.55;'>{text}</div>
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  TAB 3 — MODEL LEADERBOARD
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-hdr'>🏆 Model Leaderboard</div>", unsafe_allow_html=True)

    mc = mc_df.copy().sort_values('Test Accuracy', ascending=False).reset_index(drop=True)
    mc.index += 1

    def color_ov(val):
        return 'color:#f87171;font-weight:bold' if val=='Y' else 'color:#4ade80;font-weight:bold'
    def color_acc(val):
        if val >= 0.93:   return 'color:#4ade80;font-weight:600'
        elif val >= 0.91: return 'color:#fbbf24'
        return 'color:#f87171'

    styled = (mc.style
              .map(color_ov,  subset=['Overfitting'])
              .map(color_acc, subset=['Test Accuracy'])
              .format({'Train Accuracy':'{:.4f}','Test Accuracy':'{:.4f}','F1 Score':'{:.4f}'})
              .set_properties(**{'background-color':'rgba(15,42,19,0.8)',
                                 'color':'#86efac','font-size':'13px'}))
    st.dataframe(styled, use_container_width=True)

    m1, m2 = st.columns(2)
    with m1:
        fig, ax = plt.subplots(figsize=(7, 5))
        colors_b = ['#4ade80' if m==mc.iloc[0]['Model'] else '#22d3ee' for m in mc['Model']]
        bars = ax.barh(mc['Model'][::-1], mc['Test Accuracy'][::-1],
                       color=colors_b[::-1], edgecolor='none', height=0.55)
        ax.set_xlabel('Test Accuracy')
        ax.set_title('Test Accuracy by Model', fontsize=11, fontweight='bold')
        ax.set_xlim(0.78, 1.02)
        for bar, val in zip(bars, mc['Test Accuracy'][::-1]):
            ax.text(val+0.003, bar.get_y()+bar.get_height()/2,
                    f'{val:.4f}', va='center', fontsize=9, color='#86efac')
        fig.tight_layout(); st.pyplot(fig); plt.close()

    with m2:
        fig, ax = plt.subplots(figsize=(7, 5))
        x = np.arange(len(mc)); w = 0.35
        ax.bar(x-w/2, mc['Train Accuracy'], w, color='#a78bfa', alpha=0.8, label='Train', edgecolor='none')
        ax.bar(x+w/2, mc['Test Accuracy'],  w, color='#4ade80', alpha=0.8, label='Test',  edgecolor='none')
        ax.set_xticks(x)
        ax.set_xticklabels(mc['Model'], rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0.78, 1.06); ax.set_ylabel('Accuracy')
        ax.set_title('Train vs Test Accuracy', fontsize=11, fontweight='bold')
        ax.legend(facecolor='#0d2210', edgecolor='#1a4023', labelcolor='#86efac')
        fig.tight_layout(); st.pyplot(fig); plt.close()

    best_row = mc.iloc[0]
    ov_color = '#f87171' if best_row['Overfitting']=='Y' else '#4ade80'
    st.markdown(f"""
    <div style='background:linear-gradient(135deg,rgba(74,222,128,0.10),rgba(34,211,238,0.07));
                border:1px solid rgba(74,222,128,0.35);border-radius:14px;
                padding:1.3rem 2rem;margin-top:1rem;'>
        <div style='font-size:1.05rem;font-weight:800;color:#4ade80;margin-bottom:0.4rem;'>
            🥇 Winner: {best_row['Model']}
        </div>
        <div style='font-size:0.83rem;color:#86efac;line-height:1.8;'>
            Test Accuracy <b style='color:#4ade80'>{best_row['Test Accuracy']:.4f}</b> &nbsp;|&nbsp;
            F1 Score <b style='color:#22d3ee'>{best_row['F1 Score']:.4f}</b> &nbsp;|&nbsp;
            Overfitting: <b style='color:{ov_color}'>{best_row['Overfitting']}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  TAB 4 — DATASET
# ════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-hdr'>📋 Dataset Preview</div>", unsafe_allow_html=True)
    d1,d2,d3,d4 = st.columns(4)
    d1.metric("Rows",    f"{len(df):,}")
    d2.metric("Columns", f"{len(df.columns)}")
    d3.metric("Classes", "7")
    d4.metric("Missing", "0")

    st.dataframe(df.head(60), use_container_width=True)

    st.markdown("<div class='section-hdr'>📐 Statistical Summary</div>", unsafe_allow_html=True)
    st.dataframe(df.describe().T.style.format("{:.3f}")
                 .set_properties(**{'background-color':'rgba(15,42,19,0.8)','color':'#86efac'}),
                 use_container_width=True)

    st.markdown("<div class='section-hdr'>📖 Data Dictionary</div>", unsafe_allow_html=True)
    dd = pd.DataFrame([
        ["Area",            "int",   "Number of pixels within bean boundary"],
        ["Perimeter",       "float", "Length of the bean border (pixels)"],
        ["MajorAxisLength", "float", "Longest axis of the fitted ellipse"],
        ["MinorAxisLength", "float", "Perpendicular shortest axis"],
        ["AspectRatio",     "float", "Ratio of MajorAxis / MinorAxis"],
        ["Eccentricity",    "float", "Eccentricity of fitted ellipse (0=circle, 1=line)"],
        ["ConvexArea",      "int",   "Pixels in smallest convex polygon around bean"],
        ["EquivDiameter",   "float", "Diameter of circle with same area as bean"],
        ["Extent",          "float", "Ratio of bean pixels to bounding-box pixels"],
        ["Solidity",        "float", "Ratio of pixels in convex hull to bean area"],
        ["Roundness",       "float", "4πA / P² — circular shape measure"],
        ["Compactness",     "float", "EquivDiameter / MajorAxisLength"],
        ["ShapeFactor1",    "float", "MajorAxisLength / Area"],
        ["ShapeFactor2",    "float", "MinorAxisLength / Area"],
        ["ShapeFactor3",    "float", "Area / MajorAxisLength²"],
        ["ShapeFactor4",    "float", "Area / (MajorAxisLength × MinorAxisLength)"],
        ["Class",           "str",   "TARGET: SEKER, BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SIRA"],
    ], columns=["Feature","Type","Description"])
    st.dataframe(dd, use_container_width=True, hide_index=True)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<hr>
<div style='text-align:center;padding:0.8rem 0;font-size:0.72rem;color:#2d5c3a;'>
    🫘 Dry Bean Classifier · <b style='color:#4ade80;'>Madhusudan Manna</b> ·
    Best Model: {best_name} · 13,611 samples · 7 classes · 16 features
</div>
""", unsafe_allow_html=True)
