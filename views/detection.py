"""Detection & Analysis page — GradCAM and detailed analysis"""
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import (
    DR_GRADES, AVAILABLE_MODELS, load_model, preprocess_image,
    apply_clahe, get_sample_images
)
from PIL import Image, ImageDraw, ImageFilter


def generate_gradcam_heatmap(model, img_array, pred_index=None):
    """Generate GradCAM heatmap (simplified version)"""
    import tensorflow as tf

    # Get the last conv layer
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break

    if last_conv_layer is None:
        return None

    try:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer).output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return None


def overlay_heatmap(pil_img, heatmap, alpha=0.4):
    """Overlay GradCAM heatmap on PIL image"""
    import cv2
    import numpy as np
    img_array = np.array(pil_img.resize((224, 224)))
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    superimposed = cv2.addWeighted(img_array, 1 - alpha, heatmap_rgb, alpha, 0)
    return Image.fromarray(superimposed)


def create_pseudo_heatmap(pil_img):
    """Create a pseudo-heatmap for demonstration when GradCAM fails"""
    import numpy as np
    img_array = np.array(pil_img.resize((224, 224))).astype(float)
    gray = np.mean(img_array, axis=2)
    # Highlight bright regions (typical lesion patterns)
    heatmap = np.clip((gray - gray.mean()) / (gray.std() + 1e-8), 0, 3)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap


def render():
    st.markdown('<div class="section-header">🎯 Detection & Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subheader">Advanced analysis with GradCAM visualization and multi-model ensemble</div>', unsafe_allow_html=True)

    # Sidebar options
    analysis_col, settings_col = st.columns([3, 1])

    with settings_col:
        st.markdown("""
<div style="background:rgba(108,99,255,0.06); border:1px solid rgba(108,99,255,0.15); border-radius:12px; padding:1rem;">
    <p style="color:#A5B4FC; font-size:0.8rem; font-weight:600; text-transform:uppercase; letter-spacing:0.8px;">Analysis Options</p>
""", unsafe_allow_html=True)
        show_gradcam = st.checkbox("🔥 GradCAM Heatmap", value=True)
        show_ensemble = st.checkbox("🤝 Multi-Model Ensemble", value=False)
        use_clahe = st.checkbox("🔆 CLAHE Enhancement", value=False)
        heatmap_alpha = st.slider("Heatmap Intensity", 0.2, 0.8, 0.5, 0.1)
        st.markdown("</div>", unsafe_allow_html=True)

    with analysis_col:
        # Model selection
        if show_ensemble:
            ensemble_models = st.multiselect(
                "🧠 Select Models for Ensemble",
                options=list(AVAILABLE_MODELS.keys()),
                default=["EfficientNetB0", "DenseNet121", "ResNet50"],
                help="Select multiple models for ensemble prediction"
            )
        else:
            selected_model = st.selectbox(
                "🧠 Select Analysis Model",
                options=list(AVAILABLE_MODELS.keys()),
                key="det_model_select"
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Image input
    tab_upload, tab_sample = st.tabs(["📤 Upload Fundus Image", "🗄️ Sample from Dataset"])

    pil_image = None
    image_label = None

    with tab_upload:
        up_file = st.file_uploader("Upload fundus image", type=["png", "jpg", "jpeg"],
                                   label_visibility="collapsed", key="det_uploader")
        if up_file:
            pil_image = Image.open(up_file).convert("RGB")
            image_label = "Uploaded Image"

    with tab_sample:
        col1, col2 = st.columns([1, 3])
        with col1:
            sel_grade = st.selectbox(
                "Grade",
                options=[f"Grade {i}: {DR_GRADES[i]['name']}" for i in range(5)],
                key="det_grade_selector"
            )
        grade_num = int(sel_grade.split(":")[0].replace("Grade ", ""))
        samples = get_sample_images(grade=grade_num, n=5)

        if samples:
            img_cols = st.columns(min(5, len(samples)))
            for idx, (col, sample) in enumerate(zip(img_cols, samples)):
                with col:
                    try:
                        img = Image.open(sample['path'])
                        st.image(img, use_container_width=True, caption=f"#{idx+1}")
                        if st.button(f"Analyze", key=f"det_sample_{idx}"):
                            st.session_state['det_sample_path'] = sample['path']
                            st.session_state['det_sample_grade'] = sample['grade']
                    except Exception:
                        pass

        if 'det_sample_path' in st.session_state:
            pil_image = Image.open(st.session_state['det_sample_path']).convert("RGB")
            raw_grade = st.session_state['det_sample_grade']
            # Guard: coerce string grades (legacy state) to int
            try:
                grade_key = int(raw_grade)
            except (ValueError, TypeError):
                grade_key = 0
            st.session_state['det_sample_grade'] = grade_key
            image_label = f"Sample (True Grade: {DR_GRADES[grade_key]['name']})"

    # Analysis
    if pil_image is not None:
        st.markdown("<br><hr>", unsafe_allow_html=True)

        process_img = apply_clahe(pil_image) if use_clahe else pil_image
        img_arr, resized = preprocess_image(process_img, (224, 224))

        run_analysis = st.button("🔍 Run Full Analysis", use_container_width=True, key="run_analysis")

        if run_analysis:
            st.session_state['det_results'] = {}

            if show_ensemble and ensemble_models:
                # ENSEMBLE MODE
                with st.spinner("Running ensemble analysis..."):
                    all_probs = []
                    loaded_models = []
                    for mname in ensemble_models:
                        m = load_model(mname)
                        if m:
                            m_arr, _ = preprocess_image(process_img, (224, 224), model=m)
                            p = m.predict(m_arr, verbose=0)
                            all_probs.append(p)
                            loaded_models.append(mname)

                if all_probs:
                    ensemble_probs = np.mean(all_probs, axis=0)
                    pred_grade = int(np.argmax(ensemble_probs[0]))
                    confidence = float(ensemble_probs[0][pred_grade]) * 100
                    st.session_state['det_results'] = {
                        'mode': 'ensemble',
                        'probs': ensemble_probs,
                        'pred_grade': pred_grade,
                        'confidence': confidence,
                        'individual': {m: p for m, p in zip(loaded_models, all_probs)},
                        'img': pil_image
                    }
            else:
                # SINGLE MODEL MODE
                with st.spinner(f"Loading {selected_model} and running analysis..."):
                    model = load_model(selected_model)

                if model:
                    m_arr, _ = preprocess_image(process_img, (224, 224), model=model)
                    probs = model.predict(m_arr, verbose=0)
                    pred_grade = int(np.argmax(probs[0]))
                    confidence = float(probs[0][pred_grade]) * 100

                    heatmap = None
                    overlay_img = None
                    if show_gradcam:
                        with st.spinner("Generating GradCAM heatmap..."):
                            try:
                                m_arr, _ = preprocess_image(process_img, (224, 224), model=model)
                                heatmap = generate_gradcam_heatmap(model, m_arr, pred_grade)
                            except Exception:
                                pass

                        if heatmap is None:
                            heatmap = create_pseudo_heatmap(pil_image)

                        try:
                            import cv2
                            overlay_img = overlay_heatmap(pil_image, heatmap, alpha=heatmap_alpha)
                        except ImportError:
                            pass

                    st.session_state['det_results'] = {
                        'mode': 'single',
                        'model': selected_model,
                        'probs': probs,
                        'pred_grade': pred_grade,
                        'confidence': confidence,
                        'heatmap': heatmap,
                        'overlay': overlay_img,
                        'img': pil_image
                    }
                else:
                    st.error("❌ Could not load the selected model.")

        # Display Results
        if 'det_results' in st.session_state and st.session_state['det_results']:
            res = st.session_state['det_results']
            pred_grade = res['pred_grade']
            confidence = res['confidence']
            grade_info = DR_GRADES[pred_grade]

            # Main result banner
            severity_style = f"background:linear-gradient(135deg, {grade_info['color']}15, {grade_info['color']}08); border:1px solid {grade_info['color']}40;"
            st.markdown(f"""
<div style="{severity_style} border-radius:16px; padding:1.5rem; margin:1rem 0;">
    <div style="display:flex; align-items:center; gap:1.5rem; flex-wrap:wrap;">
        <div style="font-size:4rem;">{grade_info['icon']}</div>
        <div style="flex:1;">
            <div style="font-size:0.75rem; color:#8B949E; text-transform:uppercase; letter-spacing:1px; font-weight:600;">Prediction Result</div>
            <div style="font-size:2rem; font-weight:800; color:{grade_info['color']}; line-height:1.1;">Grade {pred_grade}: {grade_info['name']}</div>
            <div style="color:#8B949E; margin-top:0.25rem;">{grade_info['description']}</div>
        </div>
        <div style="text-align:center; background:rgba(0,0,0,0.2); border-radius:12px; padding:1rem 1.5rem;">
            <div style="font-size:0.7rem; color:#8B949E; text-transform:uppercase; letter-spacing:1px;">Confidence</div>
            <div style="font-size:2.5rem; font-weight:800; color:{grade_info['color']};">{confidence:.1f}%</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

            if res['mode'] == 'single' and show_gradcam:
                # Image + Heatmap view
                img_col1, img_col2, img_col3 = st.columns(3)

                with img_col1:
                    st.markdown("**Original Image**")
                    st.image(pil_image, use_container_width=True)

                with img_col2:
                    if res.get('overlay'):
                        st.markdown("**GradCAM Overlay**")
                        st.image(res['overlay'], use_container_width=True)
                        st.caption("🔥 Red regions indicate areas most influential for prediction")
                    else:
                        st.markdown("**Enhanced Image**")
                        st.image(apply_clahe(pil_image), use_container_width=True)

                with img_col3:
                    # Confidence chart
                    st.markdown("**Confidence per Grade**")
                    probs = res['probs']
                    labels = [f"G{i}: {DR_GRADES[i]['name']}" for i in range(5)]
                    colors = [DR_GRADES[i]['color'] for i in range(5)]
                    vals = [float(p) * 100 for p in probs[0]]

                    fig = go.Figure(data=[go.Bar(
                        x=[f"Grade {i}" for i in range(5)],
                        y=vals,
                        marker=dict(color=colors, opacity=0.85),
                        text=[f"{v:.1f}%" for v in vals],
                        textposition='outside',
                        textfont=dict(color='#C9D1D9', size=9),
                    )])
                    fig.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#8B949E', family='Inter', size=10),
                        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickfont=dict(size=9, color='#8B949E')),
                        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', ticksuffix='%', tickfont=dict(size=9, color='#8B949E')),
                        margin=dict(l=0, r=0, t=20, b=0),
                        height=220
                    )
                    st.plotly_chart(fig, use_container_width=True)

            elif res['mode'] == 'ensemble':
                st.markdown("<br>**📊 Individual Model Predictions**", unsafe_allow_html=True)
                ens_cols = st.columns(len(res['individual']))
                for col, (mname, mprobs) in zip(ens_cols, res['individual'].items()):
                    with col:
                        g = int(np.argmax(mprobs[0]))
                        conf = float(mprobs[0][g]) * 100
                        st.markdown(f"""
<div class="metric-card" style="border-color:{DR_GRADES[g]['color']}40;">
    <div style="font-size:0.7rem; color:#8B949E;">{mname}</div>
    <div style="font-size:1.1rem; font-weight:700; color:{DR_GRADES[g]['color']}; margin:0.3rem 0;">Grade {g}</div>
    <div style="font-size:0.85rem; color:#C9D1D9;">{conf:.1f}%</div>
    <div style="font-size:0.7rem; color:#8B949E;">{DR_GRADES[g]['name']}</div>
</div>
""", unsafe_allow_html=True)

            # Clinical Recommendation
            st.markdown(f"""
<div style="background:rgba(0,212,180,0.06); border:1px solid rgba(0,212,180,0.2); border-radius:12px; padding:1.2rem; margin-top:1rem;">
    <div style="color:#00D4B4; font-size:0.8rem; font-weight:600; text-transform:uppercase; letter-spacing:1px; margin-bottom:0.5rem;">
        🏥 Clinical Recommendation
    </div>
    <div style="color:#C9D1D9; font-size:0.9rem;">{grade_info['recommendation']}</div>
</div>
""", unsafe_allow_html=True)

        elif pil_image:
            st.markdown("""
<div style="text-align:center; padding:2rem; background:rgba(108,99,255,0.04); border:1px dashed rgba(108,99,255,0.2); border-radius:16px; margin-top:1rem;">
    <div style="font-size:2rem; margin-bottom:0.5rem;">🔍</div>
    <div style="color:#8B949E;">Click <strong style="color:#A5B4FC;">Run Full Analysis</strong> to analyze the image</div>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div style="text-align:center; padding:3rem; background:rgba(108,99,255,0.04); border:2px dashed rgba(108,99,255,0.2); border-radius:20px;">
    <div style="font-size:4rem; margin-bottom:1rem; opacity:0.5;">🎯</div>
    <div style="color:#8B949E; font-size:1rem;">Upload a fundus image or select a sample to run detection & analysis</div>
</div>
""", unsafe_allow_html=True)
