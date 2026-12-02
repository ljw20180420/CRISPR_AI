import os
import pathlib

import pandas as pd
import plotly.express as px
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


def compare_model_profile(max_del_size: int) -> None:
    revise_dir = pathlib.Path(os.environ["HOME"]) / "sdb1" / "CRISPR_AI" / "revise"

    dfs = []
    for model_name in ["Lindel", "inDelphi", "FOREcasT", "CRIfuser"]:
        for data_name in ["SX_spcas9", "SX_spymac", "SX_ispymac"]:
            for metric_name in ["GreatestCommonCrossEntropy", "MSE"]:
                dfs.append(
                    pd.read_csv(
                        revise_dir
                        / "performance"
                        / f"profile_{model_name}_{data_name}_{metric_name}.csv",
                        header=0,
                    ).assign(
                        model_name=model_name,
                        data_name=data_name,
                        metric_name=metric_name,
                    )
                )

    df = (
        pd.concat(dfs, ignore_index=True)
        .query("size > -@max_del_size", local_dict={"max_del_size": max_del_size})
        .reset_index(drop=True)
    )
    for data_name in ["SX_spcas9", "SX_spymac", "SX_ispymac"]:
        for metric_name in ["GreatestCommonCrossEntropy", "MSE"]:
            df_slice = df.query(
                "data_name == @data_name and metric_name == @metric_name"
            ).reset_index(drop=True)
            fig = px.bar(
                df_slice,
                x="size",
                y="mean_loss",
                color="model_name",
                title=data_name,
                labels={
                    "size": "indel size",
                    "mean_loss": "negative log-likelihood"
                    if metric_name == "GreatestCommonCrossEntropy"
                    else "mean square error",
                },
                barmode="group",
                template=plotly_template(),
            )
            (revise_dir / "draw").mkdir(exist_ok=True, parents=True)
            fig.write_image(
                revise_dir / "draw" / f"profile_{data_name}_{metric_name}.pdf"
            )
