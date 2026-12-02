import os
import pathlib

import datasets
import numpy as np
import pandas as pd
import torch
from common_ai.generator import MyGenerator
from tbparse import SummaryReader
from torch.utils.data import DataLoader
from tqdm import tqdm

from AI.dataset import MyDataset
from AI.preprocess.CRIfuser.model import CRIfuser
from AI.preprocess.FOREcasT.model import FOREcasT
from AI.preprocess.inDelphi.model import inDelphi
from AI.preprocess.Lindel.model import Lindel

from . import config, metric


def load_dataset(data_name: str) -> datasets.Dataset:
    return MyDataset(
        data_file="AI/dataset/dataset.json.gz",
        name=data_name,
        test_ratio=0.05,
        validation_ratio=0.05,
        seed=63036,
        random_insert_uplimit=0,
        insert_uplimit=2,
    )()


def get_dataset_split_num() -> None:
    dfs = []
    for data_name in ["SX_spcas9", "SX_spymac", "SX_ispymac"]:
        ds = load_dataset(data_name)

        for split in ["train", "validation", "test"]:
            for example in ds[split]:
                random_insert_uplimit = example["random_insert_uplimit"]
                ref1 = example["ref1"]
                ref2 = example["ref2"]
                cut1 = example["cut1"]
                cut2 = example["cut2"]
                observations = np.zeros(
                    [random_insert_uplimit + 2, len(ref2) + 1, len(ref1) + 1],
                    dtype=float,
                )
                observations = observations.flatten()
                observations[example["ob_idx"]] = example["ob_val"]
                observations = observations.reshape(
                    random_insert_uplimit + 2, len(ref2) + 1, len(ref1) + 1
                )
                random_insertion_lengths, rstart2s, rend1s = observations.nonzero()
                df = pd.DataFrame({
                    "random_insertion_length": random_insertion_lengths,
                    "rstart2": rstart2s,
                    "rend1": rend1s,
                    "num": observations[random_insertion_lengths, rstart2s, rend1s],
                })

                df = df.assign(
                    insertion_length=lambda df: df["random_insertion_length"]
                    + (df["rend1"] - cut1).clip(lower=0)
                    + (cut2 - df["rstart2"]).clip(lower=0),
                    deletion_length=lambda df: (cut1 - df["rend1"]).clip(lower=0)
                    + (df["rstart2"] - cut2).clip(lower=0),
                    profile=lambda df: pd.Categorical(
                        values=pd.Series("WT", index=df.index).case_when([
                            (
                                (df["insertion_length"] > 0)
                                & (df["deletion_length"] > 0),
                                "indel",
                            ),
                            (
                                (df["insertion_length"] == 0)
                                & (df["deletion_length"] > 0),
                                "deletion",
                            ),
                            (
                                (df["insertion_length"] > 0)
                                & (df["deletion_length"] == 0),
                                "insertion",
                            ),
                        ]),
                        categories=["WT", "deletion", "insertion", "indel"],
                        ordered=True,
                    ),
                )

                df = (
                    df.groupby("profile", as_index=False)["num"]
                    .sum()
                    .assign(data_name=data_name, split=split)
                )
                dfs.append(df)

    (pathlib.Path(os.environ["HOME"]) / "sdb1" / "CRISPR_AI" / "revise").mkdir(
        exist_ok=True, parents=True
    )
    pd.concat(dfs, ignore_index=True).groupby(
        ["data_name", "split", "profile"], as_index=False
    )["num"].sum().to_csv(
        pathlib.Path(os.environ["HOME"])
        / "sdb1"
        / "CRISPR_AI"
        / "revise"
        / "profile.csv",
        index=False,
    )


def load_model(
    model_name: str,
    data_name: str,
    metric_name: str,
    seed=63036,
    device="cuda",
):
    logs_path = (
        pathlib.Path(os.environ["HOME"])
        / "sdc1"
        / "CRISPR_results"
        / "formal"
        / "default"
        / "logs"
        / model_name
        / model_name
        / data_name
        / "default"
    )

    checkpoints_path = (
        pathlib.Path(os.environ["HOME"])
        / "sdc1"
        / "CRISPR_results"
        / "formal"
        / "default"
        / "checkpoints"
        / model_name
        / model_name
        / data_name
        / "default"
    )

    df_train = SummaryReader(os.fspath(logs_path / "train"), pivot=True).scalars
    best_epoch = df_train["step"].iloc[df_train[f"eval/{metric_name}"].argmin()].item()
    model = eval(model_name)(**config.model_config()[model_name])
    my_generator = MyGenerator(seed)
    checkpoint = torch.load(
        checkpoints_path / f"checkpoint-{best_epoch}" / "checkpoint.pt",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    my_generator.load_state_dict(checkpoint["generator"])
    setattr(model, "device", device)
    model.to(model.device)
    model.eval()

    return model, my_generator


@torch.no_grad()
def get_profile_wise_accuracy(
    model_name: str,
    data_name: str,
    metric_name: str,
    seed: int = 63036,
    device: str = "cuda",
    batch_size: int = 100,
    ext1_up: int = 25,
    ext1_down: int = 6,
    ext2_up: int = 6,
    ext2_down: int = 25,
    max_del_size: int = 44,
) -> None:
    model, my_generator = load_model(
        model_name,
        data_name,
        metric_name,
        seed,
        device,
    )

    ds = load_dataset(data_name)
    test_dataloader = DataLoader(
        dataset=ds["test"],
        batch_size=batch_size,
        collate_fn=lambda examples: examples,
    )

    if metric_name == "GreatestCommonCrossEntropy":
        mtc = metric.GreatestCommonCrossEntropyProfile(
            ext1_up,
            ext1_down,
            ext2_up,
            ext2_down,
            max_del_size,
        )
    elif metric_name == "MSE":
        mtc = metric.MSEProfile(
            ext1_up,
            ext1_down,
            ext2_up,
            ext2_down,
            max_del_size,
        )
    else:
        raise ValueError(f"Unknown metric name {metric_name}")

    for examples in tqdm(test_dataloader):
        batch = model.data_collator(
            examples, output_label=True, my_generator=my_generator
        )
        df = model.eval_output(examples, batch, my_generator)
        mtc.step(df, examples, batch)

    df_metric = mtc.epoch()

    (
        pathlib.Path(os.environ["HOME"])
        / "sdb1"
        / "CRISPR_AI"
        / "revise"
        / "performance"
    ).mkdir(exist_ok=True, parents=True)
    df_metric.to_csv(
        pathlib.Path(os.environ["HOME"])
        / "sdb1"
        / "CRISPR_AI"
        / "revise"
        / "performance"
        / f"profile_{model_name}_{data_name}_{metric_name}.csv",
        index=False,
    )
