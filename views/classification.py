"""Classification page — upload image and classify DR grade"""
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import (
    DR_GRADES, AVAILABLE_MODELS, load_model, preprocess_image,
    apply_clahe, get_sample_images, TRAIN_IMAGES_DIR
)
from PIL import Image


def render_confidence_chart(probs):
    """Render a beautiful confidence bar chart"""
    labels = [f"Grade {i}: {DR_GRADES[i]['name']}" for i in range(5)]
    colors = [DR_GRADES[i]['color'] for i in range(5)]
    vals = [float(p) * 100 for p in probs[0]]

    fig = go.Figure(data=[
        go.Bar(
            x=vals,
            y=labels,
            orientation='h',
            marker=dict(color=colors, opacity=0.85, line=dict(color='rgba(255,255,255,0.08)', width=1)),
            text=[f"{v:.1f}%" for v in vals],
            textposition='outside',
            textfont=dict(color='#C9D1D9', size=11),
            hovertemplate='<b>%{y}</b><br>Confidence: %{x:.2f}%<extra></extra>'
        )
    ])
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#8B949E', family='Inter'),
        xaxis=dict(
            range=[0, max(vals) * 1.2 + 5],
            gridcolor='rgba(255,255,255,0.05)',
            ticksuffix='%',
            tickfont=dict(color='#8B949E')
        ),
        yaxis=dict(tickfont=dict(color='#C9D1D9', size=11)),
        margin=dict(l=0, r=80, t=10, b=10),
        height=250
    )
    return fig


def render():
    st.markdown('<div class="section-header">🔬 DR Classification</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subheader">Upload a fundus photograph and classify diabetic retinopathy severity using deep learning</div>', unsafe_allow_html=True)

    # Model Selection
    col_model, col_preprocess = st.columns([2, 1])
    with col_model:
        selected_model_name = st.selectbox(
            "🧠 Select Classification Model",
            options=list(AVAILABLE_MODELS.keys()),
            help="Choose which trained deep learning model to use for classification"
        )
    with col_preprocess:
        use_clahe = st.checkbox("🔆 Apply CLAHE Enhancement", value=False,
                                help="Apply Contrast Limited Adaptive Histogram Equalization to enhance image quality")

    # Show model info
    model_info = AVAILABLE_MODELS[selected_model_name]
    st.markdown(f"""
<div class="info-box">
    <strong style="color:#00D4B4;">ℹ️ {selected_model_name}</strong>
    <span style="color:#8B949E; margin-left:1rem;">{model_info['description']}</span>
    <span class="model-chip" style="margin-left:0.5rem;">Params: {model_info['params']}</span>
    <span class="model-chip" style="margin-left:0.4rem;">Accuracy: {model_info['accuracy']}</span>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Image Source
    tab_upload, tab_sample = st.tabs(["📤 Upload Image", "🗄️ Use Sample Image"])

    uploaded_pil = None

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Drop your fundus image here",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
            key="clf_uploader"
        )
        if uploaded_file:
            uploaded_pil = Image.open(uploaded_file).convert("RGB")
            # No known ground truth for uploaded images
            st.session_state.pop('clf_true_grade', None)

    with tab_sample:
        col_g1, col_g2 = st.columns([1, 2])
        with col_g1:
            sample_grade = st.selectbox(
                "Select DR grade for sample",
                options=[f"Grade {i}: {DR_GRADES[i]['name']}" for i in range(5)],
                key="clf_grade_selector"
            )
        grade_num = int(sample_grade.split(":")[0].replace("Grade ", ""))
        samples = get_sample_images(grade=grade_num, n=6)

        if samples:
            st.markdown(f"<p style='color:#8B949E; font-size:0.85rem;'>Select a sample {DR_GRADES[grade_num]['name']} fundus image:</p>", unsafe_allow_html=True)
            img_cols = st.columns(min(6, len(samples)))
            for idx, (col, sample) in enumerate(zip(img_cols, samples)):
                with col:
                    try:
                        img = Image.open(sample['path'])
                        st.image(img, use_container_width=True, caption=f"#{idx+1}")
                        if st.button(f"Use #{idx+1}", key=f"use_sample_{idx}"):
                            st.session_state['clf_sample_path'] = sample['path']
                            st.session_state['clf_true_grade'] = grade_num
                            st.session_state['last_classified'] = False
                    except Exception:
                        pass

        if 'clf_sample_path' in st.session_state:
            uploaded_pil = Image.open(st.session_state['clf_sample_path']).convert("RGB")
            st.success(f"✅ Using sample image: {os.path.basename(st.session_state['clf_sample_path'])}")

    # Classification
    if uploaded_pil is not None:
        st.markdown("<br><hr>", unsafe_allow_html=True)
        col_img, col_result = st.columns([1, 1.5])

        with col_img:
            st.markdown("**📷 Input Fundus Image**")
            display_img = apply_clahe(uploaded_pil) if use_clahe else uploaded_pil
            st.image(display_img, use_container_width=True)
            if use_clahe:
                st.caption("✨ CLAHE enhancement applied")

            w, h = uploaded_pil.size
            st.markdown(f"""
<div style="background:rgba(108,99,255,0.06); border:1px solid rgba(108,99,255,0.15); border-radius:8px; padding:0.75rem; margin-top:0.5rem; font-size:0.8rem; color:#8B949E;">
    📐 Dimensions: {w} × {h}px<br>
    🔧 Preprocessing: {'CLAHE + Resize 224×224' if use_clahe else 'Resize 224×224 + Normalize'}
</div>
""", unsafe_allow_html=True)

        with col_result:
            st.markdown("**🎯 Classification Results**")

            classify_btn = st.button("🚀 Run Classification", use_container_width=True, key="classify_btn")

            if classify_btn or st.session_state.get('last_classified'):
                with st.spinner(f"Loading {selected_model_name} and running inference..."):
                    model = load_model(selected_model_name)

                if model is None:
                    st.error(f"❌ Could not load `{selected_model_name}`. Model file may be missing.")
                else:
                    preprocess_input = apply_clahe(uploaded_pil) if use_clahe else uploaded_pil
                    arr, resized = preprocess_image(preprocess_input, (224, 224), model=model)

                    with st.spinner("Analyzing retinal image..."):
                        probs = model.predict(arr, verbose=0)

                    predicted_grade = int(np.argmax(probs[0]))
                    confidence = float(probs[0][predicted_grade]) * 100
                    grade_info = DR_GRADES[predicted_grade]

                    st.session_state['last_classified'] = True
                    st.session_state['probs'] = probs
                    st.session_state['predicted_grade'] = predicted_grade

                    # Result display
                    st.markdown(f"""
<div class="result-panel">
<div style="display:flex; align-items:center; gap:1rem; margin-bottom:1rem;">
<div style="font-size:3rem;">{grade_info['icon']}</div>
<div>
<div style="font-size:1.6rem; font-weight:800; color:{grade_info['color']};">
Grade {predicted_grade}: {grade_info['name']}
</div>
<div style="color:#8B949E; font-size:0.9rem;">{grade_info['severity']} Severity</div>
</div>
</div>
<div style="background:rgba(0,0,0,0.2); border-radius:10px; padding:0.75rem; margin-bottom:0.75rem;">
<div style="color:#8B949E; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.8px;">Confidence</div>
<div style="font-size:1.8rem; font-weight:700; color:{grade_info['color']};">{confidence:.1f}%</div>
</div>
<div style="color:#C9D1D9; font-size:0.88rem; line-height:1.5; margin-bottom:0.75rem;">
<strong>Description:</strong> {grade_info['description']}
</div>
<div style="background:rgba(0,212,180,0.06); border:1px solid rgba(0,212,180,0.2); border-radius:8px; padding:0.75rem;">
<div style="color:#00D4B4; font-size:0.78rem; font-weight:600; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:0.3rem;">
🏥 Clinical Recommendation
</div>
<div style="color:#C9D1D9; font-size:0.85rem;">{grade_info['recommendation']}</div>
</div>
</div>
""", unsafe_allow_html=True)

                    # Low-confidence warning
                    if confidence < 50.0:
                        sorted_grades = np.argsort(probs[0])[::-1]
                        second_grade = int(sorted_grades[1])
                        second_conf = float(probs[0][second_grade]) * 100
                        second_info = DR_GRADES[second_grade]
                        st.warning(
                            f"⚠️ **Low confidence ({confidence:.1f}%)** — The model is uncertain. "
                            f"Next most likely: **Grade {second_grade}: {second_info['name']}** ({second_conf:.1f}%). "
                            "Consider using a different model or enabling CLAHE enhancement.",
                            icon="🔍"
                        )

                    # Show true grade label when using a sample image
                    if 'clf_true_grade' in st.session_state:
                        true_g = st.session_state['clf_true_grade']
                        true_info = DR_GRADES[true_g]
                        match = predicted_grade == true_g
                        match_color = "#51CF66" if match else "#FF5C5C"
                        match_text = "✅ Correct" if match else "❌ Mismatch"
                        st.markdown(f"""
<div style="background:rgba(108,99,255,0.08); border:1px solid rgba(108,99,255,0.2); border-radius:8px; padding:0.75rem; margin-top:0.5rem; font-size:0.85rem;">
<span style="color:#8B949E;">True Grade (sample label):</span>
<strong style="color:{true_info['color']};"> Grade {true_g}: {true_info['name']}</strong>
&nbsp;&nbsp;<span style="color:{match_color}; font-weight:600;">{match_text}</span>
</div>
""", unsafe_allow_html=True)


            if 'probs' in st.session_state:
                st.markdown("<br>**📊 Confidence Distribution**", unsafe_allow_html=True)
                fig = render_confidence_chart(st.session_state['probs'])
                st.plotly_chart(fig, use_container_width=True)

    else:
        st.markdown("""
<div style="text-align:center; padding:3rem; background:rgba(108,99,255,0.04); border:2px dashed rgba(108,99,255,0.2); border-radius:20px;">
    <div style="font-size:4rem; margin-bottom:1rem; opacity:0.5;">👁️</div>
    <div style="color:#8B949E; font-size:1rem;">Upload a fundus photograph or select a sample image to begin classification</div>
</div>
""", unsafe_allow_html=True)
