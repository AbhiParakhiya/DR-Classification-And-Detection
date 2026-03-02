"""About Diabetic Retinopathy page"""
import streamlit as st
import plotly.graph_objects as go
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import DR_GRADES


def render():
    st.markdown('<div class="section-header">ℹ️ About Diabetic Retinopathy</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subheader">Educational information about DR, its stages, and the AI detection system</div>', unsafe_allow_html=True)

    # What is DR
    st.markdown("""
<div class="info-box" style="margin-bottom:1rem;">
    <h3 style="color:#A5B4FC; margin-top:0;">👁️ What is Diabetic Retinopathy?</h3>
    <p style="color:#C9D1D9; line-height:1.7;">
        Diabetic Retinopathy (DR) is a diabetes complication affecting the eyes. It's caused by damage to 
        blood vessels of the light-sensitive tissue at the back of the eye (retina). At first, diabetic 
        retinopathy may cause no symptoms or only mild vision problems. Eventually, it can cause vision loss.
    </p>
    <p style="color:#C9D1D9; line-height:1.7;">
        The condition can develop in anyone who has type 1 or type 2 diabetes. The longer a person has 
        diabetes and the less controlled blood sugar is, the more likely they are to develop this eye complication.
    </p>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="info-box">
    <h3 style="color:#A5B4FC; margin-top:0;">📊 Global Impact</h3>
    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:1rem; margin-top:0.5rem;">
        <div style="background:rgba(108,99,255,0.1); border-radius:10px; padding:0.75rem; text-align:center;">
            <div style="font-size:1.8rem; font-weight:700; color:#6C63FF;">463M</div>
            <div style="font-size:0.75rem; color:#8B949E;">Adults with Diabetes Worldwide</div>
        </div>
        <div style="background:rgba(0,212,180,0.1); border-radius:10px; padding:0.75rem; text-align:center;">
            <div style="font-size:1.8rem; font-weight:700; color:#00D4B4;">~35%</div>
            <div style="font-size:0.75rem; color:#8B949E;">Diabetes patients develop DR</div>
        </div>
        <div style="background:rgba(255,169,77,0.1); border-radius:10px; padding:0.75rem; text-align:center;">
            <div style="font-size:1.8rem; font-weight:700; color:#FFA94D;">#1</div>
            <div style="font-size:0.75rem; color:#8B949E;">Cause of preventable blindness</div>
        </div>
        <div style="background:rgba(255,92,92,0.1); border-radius:10px; padding:0.75rem; text-align:center;">
            <div style="font-size:1.8rem; font-weight:700; color:#FF5C5C;">90%</div>
            <div style="font-size:0.75rem; color:#8B949E;">Vision loss is preventable</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    # DR Stages
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📋 DR Severity Stages in Detail</div>', unsafe_allow_html=True)

    for i in range(5):
        grade = DR_GRADES[i]
        with st.expander(f"{grade['icon']} Grade {i}: {grade['name']} — {grade['severity']}"):
            col_a, col_b = st.columns([2, 1])
            with col_a:
                st.markdown(f"**Description:** {grade['description']}")
                if i == 0:
                    st.markdown("""
                    - No lesions visible on fundus examination
                    - Blood vessels appear normal
                    - Risk: Low
                    """)
                elif i == 1:
                    st.markdown("""
                    - Microaneurysms only (tiny balloon-like swellings in retinal vessels)
                    - No other changes visible
                    - Risk: Mild progression over 1-5 years
                    """)
                elif i == 2:
                    st.markdown("""
                    - Microaneurysms plus one or more of: retinal hemorrhages, hard exudates, soft exudates
                    - Less than severe NPDR criteria
                    - Risk: 12-27% chance of progression to PDR within 1 year
                    """)
                elif i == 3:
                    st.markdown("""
                    - More than 20 intraretinal hemorrhages in each of 4 quadrants
                    - Definite venous beading in ≥2 quadrants
                    - IRMA in ≥1 quadrant
                    - Risk: ~52% chance of progression to PDR within 1 year
                    """)
                elif i == 4:
                    st.markdown("""
                    - New blood vessel growth (neovascularization) on the disc, retina, or iris
                    - Traction retinal detachment possible
                    - Vitreous hemorrhage possible
                    - Risk: HIGH for severe vision loss
                    """)

            with col_b:
                st.markdown(f"""
<div style="background:{grade['color']}10; border:1px solid {grade['color']}30; border-radius:12px; padding:1rem;">
    <div style="font-size:0.75rem; color:#8B949E; font-weight:600; text-transform:uppercase; margin-bottom:0.5rem;">Clinical Recommendation</div>
    <div style="color:#C9D1D9; font-size:0.85rem; line-height:1.5;">{grade['recommendation']}</div>
</div>
""", unsafe_allow_html=True)

    # AI System Architecture
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🤖 AI System Architecture</div>', unsafe_allow_html=True)

    st.markdown("""
<div style="background:var(--card-bg); border:1px solid var(--card-border); border-radius:16px; padding:2rem;">
    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:1rem;">
        <div style="text-align:center;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">📸</div>
            <div style="color:#A5B4FC; font-weight:600; font-size:0.9rem;">1. Image Input</div>
            <div style="color:#8B949E; font-size:0.8rem; margin-top:0.3rem;">Fundus photograph (PNG/JPG)</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">⚙️</div>
            <div style="color:#A5B4FC; font-weight:600; font-size:0.9rem;">2. Preprocessing</div>
            <div style="color:#8B949E; font-size:0.8rem; margin-top:0.3rem;">Resize 224×224 + CLAHE + Normalize</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">🧠</div>
            <div style="color:#A5B4FC; font-weight:600; font-size:0.9rem;">3. Deep Learning</div>
            <div style="color:#8B949E; font-size:0.8rem; margin-top:0.3rem;">CNN Feature Extraction & Classification</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">📊</div>
            <div style="color:#A5B4FC; font-weight:600; font-size:0.9rem;">4. Grade Prediction</div>
            <div style="color:#8B949E; font-size:0.8rem; margin-top:0.3rem;">Softmax probabilities for 5 grades</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">🔥</div>
            <div style="color:#A5B4FC; font-weight:600; font-size:0.9rem;">5. GradCAM</div>
            <div style="color:#8B949E; font-size:0.8rem; margin-top:0.3rem;">Visual explanation heatmap</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    # Dataset info
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📁 Dataset & Training</div>', unsafe_allow_html=True)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown("""
<div class="info-box">
    <h4 style="color:#A5B4FC; margin-top:0;">📂 APTOS 2019 Dataset</h4>
    <ul style="color:#C9D1D9; font-size:0.85rem; line-height:1.8;">
        <li>3,662 high-quality fundus photographs</li>
        <li>Graded by trained ophthalmologists</li>
        <li>5 severity classes (0–4)</li>
        <li>Variable image resolution</li>
        <li>Kaggle Blindness Detection Competition</li>
    </ul>
</div>
""", unsafe_allow_html=True)

    with col_d2:
        st.markdown("""
<div class="info-box">
    <h4 style="color:#A5B4FC; margin-top:0;">🔧 Training Configuration</h4>
    <ul style="color:#C9D1D9; font-size:0.85rem; line-height:1.8;">
        <li>Transfer learning from ImageNet weights</li>
        <li>Fine-tuning with frozen/unfrozen layers</li>
        <li>Data augmentation (flip, rotate, zoom)</li>
        <li>Focal loss for class imbalance</li>
        <li>Keras Tuner for hyperparameter optimization</li>
        <li>Early stopping + learning rate scheduling</li>
    </ul>
</div>
""", unsafe_allow_html=True)

    # Footer
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
<div style="text-align:center; padding:2rem; background:rgba(108,99,255,0.04); border:1px solid rgba(108,99,255,0.1); border-radius:16px;">
    <div style="font-size:2rem; margin-bottom:0.5rem;">⚠️</div>
    <div style="color:#FFA94D; font-size:0.9rem; font-weight:600; margin-bottom:0.5rem;">Medical Disclaimer</div>
    <div style="color:#8B949E; font-size:0.8rem; max-width:600px; margin:0 auto; line-height:1.6;">
        This AI system is intended for <strong style="color:#C9D1D9;">educational and research purposes only</strong>. 
        It should not be used as a substitute for professional medical diagnosis. 
        Always consult a qualified ophthalmologist for medical advice and treatment.
    </div>
</div>
""", unsafe_allow_html=True)
