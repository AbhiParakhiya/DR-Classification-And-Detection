import streamlit as st

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="RetinaScan AI — DR Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- GLOBAL CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700&display=swap');

:root {
    --primary: #6C63FF;
    --primary-dark: #4F46E5;
    --accent: #00D4B4;
    --danger: #FF5C5C;
    --warn: #FFA94D;
    --success: #51CF66;
    --dark-bg: #0D1117;
    --card-bg: #161B27;
    --card-border: rgba(108,99,255,0.2);
    --text-primary: #E8EAED;
    --text-secondary: #8B949E;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--dark-bg) !important;
}

.stApp {
    background: linear-gradient(135deg, #0D1117 0%, #0F1623 50%, #111827 100%);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #0D1117 100%);
    border-right: 1px solid rgba(108,99,255,0.15);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

/* Cards */
.hero-card {
    background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(0,212,180,0.08));
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 20px;
    padding: 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}

.hero-card::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(108,99,255,0.12) 0%, transparent 70%);
    border-radius: 50%;
}

.metric-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}

.metric-card:hover {
    border-color: var(--primary);
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(108,99,255,0.2);
}

.grade-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.4rem 1rem;
    border-radius: 50px;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.grade-0 { background: rgba(81,207,102,0.15); color: #51CF66; border: 1px solid rgba(81,207,102,0.3); }
.grade-1 { background: rgba(255,212,59,0.15); color: #FFD43B; border: 1px solid rgba(255,212,59,0.3); }
.grade-2 { background: rgba(255,169,77,0.15); color: #FFA94D; border: 1px solid rgba(255,169,77,0.3); }
.grade-3 { background: rgba(255,130,66,0.15); color: #FF8242; border: 1px solid rgba(255,130,66,0.3); }
.grade-4 { background: rgba(255,92,92,0.15); color: #FF5C5C; border: 1px solid rgba(255,92,92,0.3); }

.result-panel {
    background: linear-gradient(135deg, rgba(108,99,255,0.1), rgba(0,212,180,0.05));
    border: 1px solid rgba(108,99,255,0.25);
    border-radius: 20px;
    padding: 2rem;
}

.section-header {
    font-family: 'Outfit', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #E8EAED;
    margin-bottom: 0.5rem;
}

.section-subheader {
    color: #8B949E;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}

.model-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(108,99,255,0.12);
    border: 1px solid rgba(108,99,255,0.25);
    border-radius: 8px;
    padding: 0.3rem 0.8rem;
    font-size: 0.8rem;
    color: #A5B4FC;
    font-weight: 500;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6C63FF, #4F46E5) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(108,99,255,0.3) !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #7C73FF, #5F56F5) !important;
    box-shadow: 0 6px 20px rgba(108,99,255,0.45) !important;
    transform: translateY(-1px) !important;
}

/* Headings */
h1, h2, h3 { font-family: 'Outfit', sans-serif !important; }
h1 { color: #E8EAED !important; }
h2 { color: #C9D1D9 !important; }
h3 { color: #B1BAC4 !important; }

/* Selectbox, Slider */
.stSelectbox > div > div {
    background-color: #1C2333 !important;
    border: 1px solid rgba(108,99,255,0.2) !important;
    border-radius: 10px !important;
    color: #E8EAED !important;
}

/* File uploader */
.stFileUploader {
    border: 2px dashed rgba(108,99,255,0.3) !important;
    border-radius: 16px !important;
    background: rgba(108,99,255,0.04) !important;
}

/* Tabs */
.stTabs [role="tablist"] {
    background: rgba(108,99,255,0.08);
    border-radius: 12px;
    padding: 4px;
}

.stTabs [role="tab"] {
    border-radius: 10px;
    color: #8B949E;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6C63FF, #4F46E5) !important;
    color: white !important;
}

/* Progress bars */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #6C63FF, #00D4B4) !important;
}

/* Divider */
hr {
    border: none !important;
    border-top: 1px solid rgba(108,99,255,0.15) !important;
    margin: 1.5rem 0 !important;
}

/* Metrics */
[data-testid="metric-container"] {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 1rem;
}

/* Alert */
.stAlert {
    border-radius: 12px !important;
}

/* Text */
p { color: #C9D1D9; }

.glow-text {
    background: linear-gradient(135deg, #6C63FF, #00D4B4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.severity-indicator {
    width: 12px;
    height: 12px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
}

.navbar-logo {
    font-family: 'Outfit', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: white;
    letter-spacing: -0.5px;
}

/* Footer */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    color: #4A5568;
    font-size: 0.8rem;
}

/* Sidebar nav */
.nav-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.75rem 1rem;
    border-radius: 10px;
    margin: 2px 0;
    color: #8B949E;
    font-size: 0.9rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
}

.nav-item:hover, .nav-item.active {
    background: rgba(108,99,255,0.12);
    color: #A5B4FC;
}

.info-box {
    background: rgba(0,212,180,0.06);
    border: 1px solid rgba(0,212,180,0.2);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
}

/* Spinner */
[data-testid="stSpinner"] {
    color: #6C63FF !important;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("""
<div style="text-align:center; padding: 1rem 0 2rem;">
    <div style="font-size:3rem; margin-bottom:0.5rem;">👁️</div>
    <div class="navbar-logo"><span class="glow-text">RetinaScan AI</span></div>
    <div style="color:#4A5568; font-size:0.75rem; margin-top:4px;">Diabetic Retinopathy Detection</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<p style='color:#8B949E; font-size:0.75rem; font-weight:600; letter-spacing:1px; text-transform:uppercase; padding-left:8px;'>Navigation</p>", unsafe_allow_html=True)

    page = st.radio(
        label="",
        options=["🏠 Dashboard", "🔬 Classification", "🎯 Detection & Analysis", "📊 Model Comparison", "ℹ️ About DR"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("""
<div style="padding: 1rem; background: rgba(108,99,255,0.08); border-radius:12px; border:1px solid rgba(108,99,255,0.15);">
    <p style="color:#8B949E; font-size:0.75rem; font-weight:600; letter-spacing:1px; text-transform:uppercase; margin-bottom:0.5rem;">System Status</p>
    <div style="display:flex; align-items:center; gap:8px; margin:4px 0;">
        <div style="width:8px;height:8px;border-radius:50%;background:#51CF66;box-shadow:0 0 6px #51CF66;"></div>
        <span style="color:#C9D1D9; font-size:0.85rem;">Models Loaded</span>
    </div>
    <div style="display:flex; align-items:center; gap:8px; margin:4px 0;">
        <div style="width:8px;height:8px;border-radius:50%;background:#51CF66;box-shadow:0 0 6px #51CF66;"></div>
        <span style="color:#C9D1D9; font-size:0.85rem;">Dataset Ready</span>
    </div>
    <div style="display:flex; align-items:center; gap:8px; margin:4px 0;">
        <div style="width:8px;height:8px;border-radius:50%;background:#51CF66;box-shadow:0 0 6px #51CF66;"></div>
        <span style="color:#C9D1D9; font-size:0.85rem;">GPU Active</span>
    </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="footer">
    Built with ❤️ using<br/>TensorFlow + Streamlit<br/>
    <span style="color:#6C63FF;">v2.0.0</span>
</div>
""", unsafe_allow_html=True)

# --- PAGE ROUTING ---
if page == "🏠 Dashboard":
    import views.dashboard as dashboard
    dashboard.render()
elif page == "🔬 Classification":
    import views.classification as classification
    classification.render()
elif page == "🎯 Detection & Analysis":
    import views.detection as detection
    detection.render()
elif page == "📊 Model Comparison":
    import views.model_comparison as model_comparison
    model_comparison.render()
elif page == "ℹ️ About DR":
    import views.about as about
    about.render()
