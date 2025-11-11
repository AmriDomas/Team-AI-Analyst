import plotly.express as px
import plotly.graph_objects as go

def style_plot(fig):
    """Apply consistent dark mode Plotly styling across all visualizations"""
    # ✨ Tooltip (hover) style
    fig.update_traces(
        hoverlabel=dict(
            bgcolor="#FFFFFF",   # white tooltip background
            font_color="#000000",  # black text for contrast
            font_size=13,
            font_family="Arial"
        ),
        marker=dict(
            line=dict(width=0)  # cleaner bar outlines
        )
    )

    # 🌙 Layout & background styling
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#121212",       # main chart background
        paper_bgcolor="#121212",      # surrounding background
        title_font=dict(size=18, color="#FFFFFF", family="Arial Bold"),
        font=dict(size=12, color="#E0E0E0", family="Arial"),
        hovermode="closest",
        margin=dict(l=50, r=50, t=60, b=50),

        # 🎯 Axis style
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.1)",
            color="#E0E0E0",
            zeroline=False
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.1)",
            color="#E0E0E0",
            zeroline=False
        ),

        # 🧠 Legend style
        legend=dict(
            bgcolor="rgba(18,18,18,0.5)",
            bordercolor="rgba(255,255,255,0.2)",
            borderwidth=1,
            font=dict(color="#E0E0E0", size=11)
        )
    )

    return fig


