"""Dashboard page - overview and dataset statistics"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import load_train_data, DR_GRADES, AVAILABLE_MODELS, get_sample_images, TRAIN_IMAGES_DIR

from PIL import Image


def render():
    # Hero Section
    st.markdown("""
<div class="hero-card">
    <div style="display:flex; align-items:flex-start; justify-content:space-between; flex-wrap:wrap; gap:1rem;">
        <div>
            <h1 style="font-size:2.5rem; font-weight:800; margin:0; line-height:1.1;">
                <span class="glow-text">RetinaScan AI</span>
            </h1>
            <h2 style="font-size:1.1rem; font-weight:400; color:#8B949E; margin:0.5rem 0;">
                Diabetic Retinopathy Classification & Detection Platform
            </h2>
            <p style="color:#6B7280; margin:1rem 0; max-width:600px; line-height:1.6;">
                A state-of-the-art deep learning pipeline combining 
                <strong style="color:#A5B4FC;">multiple CNN architectures</strong> — EfficientNet, DenseNet, ResNet, 
                InceptionV3 & VGG19 — for automated DR grading from fundus photographs.
            </p>
            <div style="display:flex; gap:0.5rem; flex-wrap:wrap; margin-top:1rem;">
                <span class="model-chip">🧠 12 Models</span>
                <span class="model-chip">📊 5 DR Grades</span>
                <span class="model-chip">🔬 Fundus Imaging</span>
                <span class="model-chip">⚡ Real-time Inference</span>
            </div>
        </div>
        <div style="font-size:6rem; opacity:0.4; flex-shrink:0;">👁️</div>
    </div>
</div>
""", unsafe_allow_html=True)

    # Dataset Stats
    df = load_train_data()

    if not df.empty:
        total = len(df)
        grade_counts = df['diagnosis'].value_counts().sort_index()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📁 Training Images", f"{total:,}")
        with col2:
            st.metric("🏷️ DR Grades", "5 (0–4)")
        with col3:
            st.metric("🧠 Deep Learning Models", len(AVAILABLE_MODELS))
        with col4:
            no_dr_pct = round(grade_counts.get(0, 0) / total * 100, 1)
            st.metric("✅ No DR Cases", f"{no_dr_pct}%")

        st.markdown("<br>", unsafe_allow_html=True)

        # Charts
        col_left, col_right = st.columns([1.2, 1])

        with col_left:
            st.markdown('<div class="section-header">📊 Dataset Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-subheader">Distribution of DR severity grades in training data</div>', unsafe_allow_html=True)

            grade_labels = [f"Grade {g}: {DR_GRADES[g]['name']}" for g in range(5)]
            colors = [DR_GRADES[g]['color'] for g in range(5)]
            values = [grade_counts.get(g, 0) for g in range(5)]

            fig = go.Figure(data=[
                go.Bar(
                    x=[DR_GRADES[g]['name'] for g in range(5)],
                    y=values,
                    marker=dict(
                        color=colors,
                        opacity=0.85,
                        line=dict(color='rgba(255,255,255,0.1)', width=1)
                    ),
                    text=[f"{v:,}" for v in values],
                    textposition='outside',
                    textfont=dict(color='#C9D1D9', size=11),
                    hovertemplate='<b>%{x}</b><br>Count: %{y:,}<br>Percentage: %{customdata:.1f}%<extra></extra>',
                    customdata=[v / total * 100 for v in values]
                )
            ])
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#8B949E', family='Inter'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickfont=dict(color='#8B949E')),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickfont=dict(color='#8B949E')),
                margin=dict(l=0, r=0, t=20, b=0),
                height=320,
                bargap=0.3
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.markdown('<div class="section-header">🥧 Severity Breakdown</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-subheader">Proportion of each severity level</div>', unsafe_allow_html=True)

            fig2 = go.Figure(data=[go.Pie(
                labels=[DR_GRADES[g]['name'] for g in range(5)],
                values=values,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color='#0D1117', width=2)),
                textinfo='percent',
                textfont=dict(size=11, color='white'),
                hovertemplate='<b>%{label}</b><br>%{value:,} images<br>%{percent}<extra></extra>'
            )])
            fig2.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#8B949E', family='Inter'),
                showlegend=True,
                legend=dict(
                    orientation='v',
                    x=1.05,
                    font=dict(color='#8B949E', size=10)
                ),
                margin=dict(l=0, r=0, t=20, b=0),
                height=320,
                annotations=[dict(text=f'<b>{total:,}</b><br>Images', x=0.5, y=0.5,
                                  font=dict(size=13, color='#E8EAED'), showarrow=False)]
            )
            st.plotly_chart(fig2, use_container_width=True)

    # DR Grade Overview
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📋 DR Grade Classification System</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subheader">International Clinical Diabetic Retinopathy Disease Severity Scale</div>', unsafe_allow_html=True)

    cols = st.columns(5)
    for i, col in enumerate(cols):
        grade = DR_GRADES[i]
        with col:
            st.markdown(f"""
<div class="metric-card" style="border-color:{grade['color']}40;">
    <div style="font-size:2rem; margin-bottom:0.5rem;">{grade['icon']}</div>
    <div style="font-size:0.7rem; color:#6B7280; font-weight:600; letter-spacing:1px; text-transform:uppercase;">Grade {i}</div>
    <div style="font-size:1rem; font-weight:700; color:{grade['color']}; margin:0.3rem 0;">{grade['name']}</div>
    <div style="font-size:0.75rem; color:#8B949E; line-height:1.4;">{grade['description'][:60]}...</div>
    <div style="margin-top:0.75rem;">
        <span class="grade-badge grade-{i}">{grade['severity']}</span>
    </div>
</div>
""", unsafe_allow_html=True)

    # Sample Images
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🖼️ Sample Fundus Images</div>', unsafe_allow_html=True)

    grade_filter = st.selectbox(
        "Filter by DR Grade",
        options=["All Grades"] + [f"Grade {i}: {DR_GRADES[i]['name']}" for i in range(5)],
        key="dash_grade_filter"
    )

    selected_grade = None
    if grade_filter != "All Grades":
        selected_grade = int(grade_filter.split(":")[0].replace("Grade ", ""))

    samples = get_sample_images(grade=selected_grade, n=6)

    if samples:
        img_cols = st.columns(min(6, len(samples)))
        for idx, (col, sample) in enumerate(zip(img_cols, samples)):
            with col:
                try:
                    img = Image.open(sample['path'])
                    grade = sample['grade']
                    st.image(img, use_container_width=True, caption="")
                    st.markdown(f"""
<div style="text-align:center; margin-top:-8px;">
    <span class="grade-badge grade-{grade}" style="font-size:0.7rem;">{DR_GRADES[grade]['name']}</span>
</div>
""", unsafe_allow_html=True)
                except Exception:
                    st.markdown("⚠️ Image unavailable")
    else:
        st.info("No sample images available for the selected grade.")

    # Available Models
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🧠 Available Deep Learning Models</div>', unsafe_allow_html=True)

    model_data = []
    for name, info in AVAILABLE_MODELS.items():
        exists = os.path.exists(info['path'])
        model_data.append({
            "Model": name,
            "Parameters": info['params'],
            "Accuracy": info['accuracy'],
            "Description": info['description'],
            "Status": "✅ Ready" if exists else "❌ Not Found"
        })

    model_df = pd.DataFrame(model_data)
    st.dataframe(
        model_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("🧠 Model", width="medium"),
            "Parameters": st.column_config.TextColumn("Parameters", width="small"),
            "Accuracy": st.column_config.TextColumn("Val Accuracy", width="small"),
            "Description": st.column_config.TextColumn("Description", width="large"),
            "Status": st.column_config.TextColumn("Status", width="small"),
        }
    )
