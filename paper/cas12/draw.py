import plotly.graph_objects as go


def plotly_template() -> go.layout.Template:
    return go.layout.Template(
        layout=go.Layout(
            font={
                "size": 12,
                "color": "black",
            },
        )
    )
