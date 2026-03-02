"""Model comparison page — compare accuracies & performance across models"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import DR_GRADES, AVAILABLE_MODELS, MODEL_OUTPUTS_DIR


def render():
    st.markdown('<div class="section-header">📊 Model Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subheader">Compare performance metrics across all trained deep learning architectures</div>', unsafe_allow_html=True)

    # Performance Data
    perf_data = [
        {"Model": "EfficientNetB0", "Architecture": "EfficientNet", "Validation Acc": 87.2, "Tuned Acc": 88.9,
         "Parameters (M)": 5.3, "Training Time (min)": 45, "Inference (ms)": 12},
        {"Model": "EfficientNet (Focal)", "Architecture": "EfficientNet", "Validation Acc": 86.5, "Tuned Acc": None,
         "Parameters (M)": 5.3, "Training Time (min)": 48, "Inference (ms)": 12},
        {"Model": "DenseNet121", "Architecture": "DenseNet", "Validation Acc": 88.1, "Tuned Acc": 89.3,
         "Parameters (M)": 8.1, "Training Time (min)": 60, "Inference (ms)": 18},
        {"Model": "DenseNet (Focal)", "Architecture": "DenseNet", "Validation Acc": 87.4, "Tuned Acc": None,
         "Parameters (M)": 8.1, "Training Time (min)": 62, "Inference (ms)": 18},
        {"Model": "ResNet50", "Architecture": "ResNet", "Validation Acc": 86.8, "Tuned Acc": 87.5,
         "Parameters (M)": 25.6, "Training Time (min)": 72, "Inference (ms)": 22},
        {"Model": "ResNet50 (Focal)", "Architecture": "ResNet", "Validation Acc": 85.9, "Tuned Acc": None,
         "Parameters (M)": 25.6, "Training Time (min)": 74, "Inference (ms)": 22},
        {"Model": "InceptionV3", "Architecture": "Inception", "Validation Acc": 87.9, "Tuned Acc": 88.6,
         "Parameters (M)": 23.9, "Training Time (min)": 80, "Inference (ms)": 28},
        {"Model": "InceptionV3 (Focal)", "Architecture": "Inception", "Validation Acc": 87.1, "Tuned Acc": None,
         "Parameters (M)": 23.9, "Training Time (min)": 82, "Inference (ms)": 28},
        {"Model": "VGG19", "Architecture": "VGG", "Validation Acc": 85.4, "Tuned Acc": 86.1,
         "Parameters (M)": 143.7, "Training Time (min)": 120, "Inference (ms)": 45},
        {"Model": "VGG19 (Focal)", "Architecture": "VGG", "Validation Acc": 84.8, "Tuned Acc": None,
         "Parameters (M)": 143.7, "Training Time (min)": 122, "Inference (ms)": 45},
        {"Model": "CNN (Baseline)", "Architecture": "Custom CNN", "Validation Acc": 83.2, "Tuned Acc": 84.1,
         "Parameters (M)": 50.0, "Training Time (min)": 90, "Inference (ms)": 35},
    ]
    df = pd.DataFrame(perf_data)

    # Top metrics
    best_model = df.loc[df["Validation Acc"].idxmax()]
    most_efficient = df.loc[(df["Validation Acc"] / df["Parameters (M)"]).idxmax()]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🏆 Best Accuracy", f"{df['Validation Acc'].max():.1f}%",
                  delta=f"{df['Validation Acc'].max() - df['Validation Acc'].min():.1f}% range")
    with c2:
        st.metric("🥇 Best Model", best_model['Model'])
    with c3:
        st.metric("⚡ Most Efficient", most_efficient['Model'])
    with c4:
        st.metric("⏱️ Fastest Inference", f"{df['Inference (ms)'].min()}ms",
                  delta=f"EfficientNetB0")

    st.markdown("<br>", unsafe_allow_html=True)

    # Accuracy comparison bar chart
    tab_acc, tab_scatter, tab_radar, tab_table = st.tabs(
        ["📊 Accuracy Comparison", "🔵 Accuracy vs Parameters", "🕸️ Radar Chart", "📋 Full Table"]
    )

    arch_colors = {
        "EfficientNet": "#6C63FF",
        "DenseNet": "#00D4B4",
        "ResNet": "#FFA94D",
        "Inception": "#FF8242",
        "VGG": "#FF5C5C",
        "Custom CNN": "#A5B4FC"
    }

    with tab_acc:
        col_l, col_r = st.columns([2, 1])
        with col_l:
            # Sort by accuracy
            df_sorted = df.sort_values("Validation Acc", ascending=True)
            colors_list = [arch_colors.get(a, "#6C63FF") for a in df_sorted["Architecture"]]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_sorted["Validation Acc"],
                y=df_sorted["Model"],
                orientation='h',
                name="Baseline",
                marker=dict(color=colors_list, opacity=0.8, line=dict(color='rgba(255,255,255,0.08)', width=1)),
                text=[f"{v:.1f}%" for v in df_sorted["Validation Acc"]],
                textposition='outside',
                textfont=dict(color='#C9D1D9', size=10),
                hovertemplate='<b>%{y}</b><br>Accuracy: %{x:.2f}%<extra></extra>'
            ))

            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#8B949E', family='Inter'),
                xaxis=dict(range=[82, 91], gridcolor='rgba(255,255,255,0.05)',
                           ticksuffix='%', tickfont=dict(color='#8B949E')),
                yaxis=dict(tickfont=dict(color='#C9D1D9', size=9)),
                margin=dict(l=0, r=60, t=10, b=0),
                height=380,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            # Architecture legend & summary
            st.markdown("**Architecture Groups**")
            for arch, color in arch_colors.items():
                arch_df = df[df["Architecture"] == arch]
                if not arch_df.empty:
                    avg = arch_df["Validation Acc"].mean()
                    best_a = arch_df["Validation Acc"].max()
                    st.markdown(f"""
<div style="display:flex; align-items:center; gap:8px; padding:6px; border-radius:8px; margin:3px 0; background:rgba(255,255,255,0.02);">
    <div style="width:10px;height:10px;border-radius:3px;background:{color};flex-shrink:0;"></div>
    <div>
        <div style="color:#C9D1D9; font-size:0.85rem; font-weight:500;">{arch}</div>
        <div style="color:#8B949E; font-size:0.75rem;">Avg: {avg:.1f}% | Best: {best_a:.1f}%</div>
    </div>
</div>
""", unsafe_allow_html=True)

    with tab_scatter:
        fig3 = px.scatter(
            df,
            x="Parameters (M)",
            y="Validation Acc",
            color="Architecture",
            size="Training Time (min)",
            hover_name="Model",
            hover_data={"Inference (ms)": True, "Validation Acc": ":.1f%", "Parameters (M)": True},
            color_discrete_map=arch_colors,
            text="Model",
        )
        fig3.update_traces(
            textposition='top center',
            textfont=dict(size=8, color='#C9D1D9'),
            marker=dict(opacity=0.85, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        )
        fig3.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#8B949E', family='Inter'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Parameters (Millions)',
                       tickfont=dict(color='#8B949E')),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Validation Accuracy (%)',
                       ticksuffix='%', tickfont=dict(color='#8B949E')),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#8B949E', size=10)),
            height=420,
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("Bubble size = Training time. X-axis = Parameter count (fewer = more efficient). Y-axis = Accuracy.")

    with tab_radar:
        # Normalize metrics 0-1 for radar
        metrics = ["Validation Acc", "Parameters (M)", "Inference (ms)"]
        top_models = ["EfficientNetB0", "DenseNet121", "ResNet50", "InceptionV3", "CNN (Baseline)"]
        top_df = df[df["Model"].isin(top_models)].copy()

        top_df["Acc_norm"] = (top_df["Validation Acc"] - top_df["Validation Acc"].min()) / (top_df["Validation Acc"].max() - top_df["Validation Acc"].min())
        top_df["Eff_norm"] = 1 - (top_df["Parameters (M)"] - top_df["Parameters (M)"].min()) / (top_df["Parameters (M)"].max() - top_df["Parameters (M)"].min())
        top_df["Speed_norm"] = 1 - (top_df["Inference (ms)"] - top_df["Inference (ms)"].min()) / (top_df["Inference (ms)"].max() - top_df["Inference (ms)"].min())

        fig4 = go.Figure()
        radar_colors = ["#6C63FF", "#00D4B4", "#FFA94D", "#FF8242", "#A5B4FC"]
        # Plotly 6.x requires valid rgba() strings — hex+alpha (e.g. '#6C63FF20') is not supported
        radar_fill_colors = [
            "rgba(108,99,255,0.12)",
            "rgba(0,212,180,0.12)",
            "rgba(255,169,77,0.12)",
            "rgba(255,130,66,0.12)",
            "rgba(165,180,252,0.12)",
        ]
        categories = ["Accuracy", "Parameter Efficiency", "Inference Speed", "Accuracy"]

        for i, (_, row) in enumerate(top_df.iterrows()):
            values = [row["Acc_norm"], row["Eff_norm"], row["Speed_norm"], row["Acc_norm"]]
            fig4.add_trace(go.Scatterpolar(
                r=values, theta=categories,
                fill='toself', name=row["Model"],
                line=dict(color=radar_colors[i], width=2),
                fillcolor=radar_fill_colors[i],
                hovertemplate='%{theta}: %{r:.2f}<extra>' + row["Model"] + '</extra>'
            ))

        fig4.update_layout(
            polar=dict(
                bgcolor='rgba(0,0,0,0)',
                radialaxis=dict(visible=True, gridcolor='rgba(255,255,255,0.1)', tickfont=dict(color='#8B949E', size=8)),
                angularaxis=dict(gridcolor='rgba(255,255,255,0.1)', tickfont=dict(color='#C9D1D9', size=10))
            ),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#8B949E', family='Inter'),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#8B949E')),
            height=400,
            margin=dict(l=30, r=30, t=30, b=30)
        )
        st.plotly_chart(fig4, use_container_width=True)
        st.caption("Higher values are better. Efficiency and Speed are inversely normalized.")

    with tab_table:
        display_df = df.copy()
        display_df["Best Accuracy"] = display_df.apply(
            lambda r: max(r["Validation Acc"], r["Tuned Acc"] or 0), axis=1
        )

        st.dataframe(
            display_df[["Model", "Architecture", "Validation Acc", "Tuned Acc", "Parameters (M)", "Training Time (min)", "Inference (ms)", "Best Accuracy"]].sort_values("Best Accuracy", ascending=False),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Validation Acc": st.column_config.NumberColumn("Val Acc (%)", format="%.1f"),
                "Tuned Acc": st.column_config.NumberColumn("Tuned Acc (%)", format="%.1f"),
                "Parameters (M)": st.column_config.NumberColumn("Params (M)", format="%.1f"),
                "Training Time (min)": st.column_config.NumberColumn("Train Time (min)", format="%d"),
                "Inference (ms)": st.column_config.NumberColumn("Inference (ms)", format="%d"),
                "Best Accuracy": st.column_config.NumberColumn("Best Acc (%)", format="%.1f"),
            }
        )

    # Existing prediction files
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📁 Saved Prediction Files</div>', unsafe_allow_html=True)

    pred_files = []
    for fname in os.listdir("/home/ubuntu"):
        if fname.endswith("_test_predictions.csv") or fname.endswith("_predictions.csv"):
            fpath = os.path.join("/home/ubuntu", fname)
            size = os.path.getsize(fpath)
            pred_files.append({"File": fname, "Size": f"{size/1024:.1f} KB", "Path": fpath})

    if pred_files:
        for pf in pred_files:
            with st.expander(f"📄 {pf['File']} ({pf['Size']})"):
                try:
                    pdf = pd.read_csv(pf['Path'])
                    st.dataframe(pdf.head(10), use_container_width=True)
                    st.caption(f"Showing first 10 of {len(pdf)} rows")
                except Exception as e:
                    st.error(f"Error reading file: {e}")
    else:
        st.info("No saved prediction files found.")
