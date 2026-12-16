import plotly.graph_objects as go

from dashboard.components import CLASS_COLORS


PLOT_BG = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(145, 166, 198, .12)"
TEXT_COLOR = "#aab8cd"
CLASS_LABELS = [f"Class {index}" for index in range(1, 5)]


def _style(fig, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG,
        font={"family": "Manrope, sans-serif", "color": TEXT_COLOR, "size": 12},
        margin={"l": 8, "r": 12, "t": 24, "b": 8},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 10},
        },
        hoverlabel={"bgcolor": "#172238", "font": {"color": "#f0f5ff"}},
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=GRID_COLOR,
        tickfont={"color": TEXT_COLOR},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont={"color": TEXT_COLOR},
    )
    return fig


def _empty(fig, message):
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"color": "#8d9cb3", "size": 13},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def defect_distribution_chart(counts, title="Defect class detections"):
    values = [int(counts.get(f"class_{index}", 0)) for index in range(1, 5)]
    fig = go.Figure()
    if not any(values):
        _empty(fig, "No inspection results in this session")
    else:
        fig.add_trace(
            go.Bar(
                x=CLASS_LABELS,
                y=values,
                marker={
                    "color": CLASS_COLORS,
                    "line": {"color": "rgba(255,255,255,.13)", "width": 1},
                },
                text=values,
                textposition="outside",
                textfont={"color": "#e6eefb"},
                hovertemplate="%{x}<br>Inspections with this class: %{y}<extra></extra>",
            )
        )
    _style(fig)
    fig.update_layout(title={"text": title, "font": {"size": 14, "color": "#dfe8f7"}})
    fig.update_yaxes(title_text="Images with a positive mask", rangemode="tozero")
    return fig


def recommendation_chart(counts):
    decisions = ["SHIP", "DOWNGRADE", "REWORK", "HUMAN_REVIEW"]
    colors = ["#35d69a", "#ffac58", "#fb647c", "#a78bfa"]
    values = [int(counts.get(decision, 0)) for decision in decisions]
    fig = go.Figure()
    if not any(values):
        _empty(fig, "Recommendations appear after the first inspection")
    else:
        fig.add_trace(
            go.Bar(
                x=decisions,
                y=values,
                marker_color=colors,
                text=values,
                textposition="outside",
                textfont={"color": "#e6eefb"},
                hovertemplate="%{x}: %{y}<extra></extra>",
            )
        )
    _style(fig)
    fig.update_layout(title={"text": "Recommendation mix", "font": {"size": 14, "color": "#dfe8f7"}})
    fig.update_yaxes(title_text="Inspection runs", rangemode="tozero")
    return fig


def area_comparison_chart(areas):
    values = [
        float(areas.get(f"class_{index}", {}).get("defect_percentage", 0.0))
        for index in range(1, 5)
    ]
    fig = go.Figure()
    if not any(values):
        _empty(fig, "No predicted defect area to compare")
    else:
        fig.add_trace(
            go.Bar(
                x=CLASS_LABELS,
                y=values,
                marker_color=CLASS_COLORS,
                text=[f"{value:.3f}%" for value in values],
                textposition="outside",
                textfont={"color": "#e6eefb"},
                hovertemplate="%{x}<br>Defect area: %{y:.4f}%<extra></extra>",
            )
        )
    _style(fig)
    fig.update_layout(title={"text": "Predicted defect area by class", "font": {"size": 14, "color": "#dfe8f7"}})
    fig.update_yaxes(title_text="Share of image (%)", rangemode="tozero")
    return fig


def validation_distribution_chart(class_metrics):
    fig = go.Figure()
    if class_metrics is None or class_metrics.empty:
        _empty(fig, "Validation class report is not available")
    elif "True Positives" not in class_metrics or "False Negatives" not in class_metrics:
        _empty(fig, "The report does not include class support counts")
    else:
        support = class_metrics["True Positives"].fillna(0) + class_metrics["False Negatives"].fillna(0)
        fig.add_trace(
            go.Bar(
                x=CLASS_LABELS[: len(support)],
                y=support.astype(int),
                marker_color=CLASS_COLORS[: len(support)],
                text=support.astype(int),
                textposition="outside",
                textfont={"color": "#e6eefb"},
                hovertemplate="%{x}<br>Annotated positive pixels: %{y:,}<extra></extra>",
            )
        )
    _style(fig)
    fig.update_layout(title={"text": "Validation defect distribution", "font": {"size": 14, "color": "#dfe8f7"}})
    fig.update_yaxes(title_text="Annotated positive pixels", rangemode="tozero")
    return fig


def class_metrics_chart(class_metrics):
    fig = go.Figure()
    if class_metrics is None or class_metrics.empty:
        _empty(fig, "Class-wise validation report is not available")
    else:
        class_column = "ClassId" if "ClassId" in class_metrics else None
        x_values = (
            class_metrics[class_column].map(lambda value: f"Class {int(value)}").tolist()
            if class_column
            else CLASS_LABELS[: len(class_metrics)]
        )
        palette = ["#20d9ff", "#a78bfa", "#ffac58", "#35d69a"]
        for metric, color in zip(
            ["Dice", "IoU", "Precision", "Recall"],
            palette,
        ):
            if metric not in class_metrics:
                continue
            fig.add_trace(
                go.Bar(
                    x=x_values,
                    y=class_metrics[metric],
                    name=metric,
                    marker_color=color,
                    hovertemplate="%{x}<br>" + metric + ": %{y:.3f}<extra></extra>",
                )
            )
        if not fig.data:
            _empty(fig, "No supported metrics found in the class report")
    _style(fig, height=370)
    fig.update_layout(
        title={"text": "Validation metrics by class", "font": {"size": 14, "color": "#dfe8f7"}},
        barmode="group",
        yaxis={"range": [0, 1], "title": "Score"},
    )
    return fig


def training_history_chart(history):
    fig = go.Figure()
    if history is None or history.empty:
        _empty(fig, "Training history is not available")
    else:
        columns_by_name = {
            str(column).lower(): column for column in history.columns
        }
        epoch_column = columns_by_name.get("epoch")
        if epoch_column is None:
            _empty(fig, "Training history report has no epoch column")
        else:
            for column, label, color in [
                ("train_loss", "Train loss", "#20d9ff"),
                ("val_loss", "Validation loss", "#a78bfa"),
                ("train_dice", "Train Dice", "#ffac58"),
                ("val_dice", "Validation Dice", "#35d69a"),
            ]:
                actual_column = columns_by_name.get(column)
                if actual_column is None:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=history[epoch_column],
                        y=history[actual_column],
                        name=label,
                        mode="lines+markers",
                        line={"color": color, "width": 2},
                        marker={"size": 6},
                        hovertemplate="Epoch %{x}<br>" + label + ": %{y:.4f}<extra></extra>",
                    )
                )
            if not fig.data:
                _empty(fig, "No supported training history columns found")
    _style(fig, height=360)
    fig.update_layout(
        title={"text": "Recorded training history", "font": {"size": 14, "color": "#dfe8f7"}},
        xaxis_title="Epoch as recorded in report",
        yaxis_title="Recorded value",
    )
    return fig
