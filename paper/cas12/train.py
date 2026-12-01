import json
import pathlib
from numbers import Number

import datasets
import numpy as np
import pandas as pd
import plotly.express as px
import sh
import torch
from common_ai.generator import MyGenerator
from common_ai.initializer import MyInitializer
from common_ai.lr_scheduler import MyLrScheduler
from common_ai.optimizer import MyOptimizer
from common_ai.utils import SeqTokenizer
from jsonargparse import Namespace
from tqdm import tqdm

from AI.inference import MyInference
from AI.metric import MSE, GreatestCommonCrossEntropy
from AI.preprocess.CRIfuser.model import CRIfuser
from AI.preprocess.FOREcasT.model import FOREcasT
from AI.preprocess.inDelphi.model import inDelphi
from AI.preprocess.Lindel.model import Lindel

from . import config, draw


def get_dataset(
    output_dir: pathlib.Path,
    extend: int,
    short_extend: int,
    train: dict,
    data_name: str,
) -> datasets.Dataset:
    df_ref = pd.read_csv(
        output_dir / "rearr.ref",
        header=None,
        names=["ref1_start", "ref1", "cut1", "cut2", "ref2", "ref2_end"],
        sep="\t",
    )
    ref_len = extend + short_extend

    data_param = train["datasets"][data_name]
    df_alg = pd.DataFrame(
        pd.read_csv(output_dir / f"{data_name}.correct", header=None).values.reshape(
            -1, 3
        ),
        columns=["header", "refline", "queryline"],
    )
    df_expand = (
        df_alg["header"]
        .str.split("\t", expand=True)
        .rename(
            columns={
                0: "idx",
                1: "count",
                2: "score",
                3: "ref_id",
                4: "udangle",
                5: "rstart1",
                6: "qstart1",
                7: "rend1",
                8: "qend1",
                9: "random",
                10: "ref1+rstart2",
                11: "qstart2",
                12: "rend2",
                13: "qend2",
                14: "ddangle",
                15: "cut1",
                16: "ref1+cut2",
            }
        )
        .astype({"ref_id": int, "rend1": int, "ref1+rstart2": int, "count": int})
        .assign(
            rstart2=lambda df: df["ref1+rstart2"] - ref_len,
            random_len=lambda df: df["random"].map(
                lambda random: min(len(random), data_param["random_insert_uplimit"] + 1)
            ),
        )[["ref_id", "rend1", "rstart2", "random", "random_len", "count"]]
    )

    ref1s = []
    ref2s = []
    cut1s = []
    cut2s = []
    scaffolds = []
    ob_idxs = []
    ob_vals = []
    insert_countss = []
    insert_count_longs = []
    for ref_id, (ref1, ref2, cut1, cut2) in enumerate(
        zip(df_ref["ref1"], df_ref["ref2"], df_ref["cut1"], df_ref["cut2"])
    ):
        ref1 = df_ref.loc[ref_id, "ref1"]
        ref2 = df_ref.loc[ref_id, "ref2"]
        cut1 = df_ref.loc[ref_id, "cut1"]
        cut2 = df_ref.loc[ref_id, "cut2"]
        ref1s.append(ref1)
        ref2s.append(ref2)
        cut1s.append(cut1)
        cut2s.append(cut2)

        ob_sparse = (
            df_expand.query("ref_id == @ref_id")
            .groupby(
                [
                    "rend1",
                    "rstart2",
                    "random_len",
                ],
                as_index=False,
            )["count"]
            .sum()
        )
        observations = np.zeros(
            [data_param["random_insert_uplimit"] + 2, len(ref2) + 1, len(ref1) + 1],
            dtype=float,
        )
        observations[
            ob_sparse["random_len"], ob_sparse["rstart2"], ob_sparse["rend1"]
        ] = ob_sparse["count"]
        observations = observations.flatten()
        (ob_idx,) = observations.nonzero()
        ob_idxs.append(ob_idx)
        ob_vals.append(observations[ob_idx])

        df_insert = (
            df_expand.query("ref_id == @ref_id")
            .groupby(
                [
                    "rend1",
                    "rstart2",
                    "random",
                ],
                as_index=False,
            )["count"]
            .sum()
        )
        alphabet = "ACGT"
        base_cutoff = len(alphabet) ** np.arange(data_param["insert_uplimit"] + 1)
        base_cutoff[0] = 0
        base_cutoff = np.cumsum(base_cutoff)
        # ACGT to 0123
        DNA_tokenizer = SeqTokenizer(alphabet)
        insert_counts = np.zeros(base_cutoff[-1])
        insert_count_long = 0
        for rend1, rstart2, random_insert, count in zip(
            df_insert["rend1"],
            df_insert["rstart2"],
            df_insert["random"],
            df_insert["count"],
        ):
            if rend1 < cut1 or rstart2 > cut2:  # deletion or indel
                continue
            insert = ref1[cut1:rend1] + random_insert + ref2[rstart2:cut2]
            if not insert:  # wildtype
                continue
            if insert.find("N") != -1:  # ambitious insertion
                continue
            if (
                len(insert) > data_param["insert_uplimit"]
            ):  # insertion length beyond insert_uplimit
                insert_count_long += count
                continue
            vec = DNA_tokenizer(insert) * (
                len(alphabet) ** np.arange(len(insert) - 1, -1, -1)
            )
            idx = base_cutoff[len(insert) - 1] + vec.sum()
            insert_counts[idx] += count
        insert_countss.append(insert_counts)
        insert_count_longs.append(insert_count_long)

    ds = datasets.Dataset.from_dict({
        "ref1": ref1s,
        "ref2": ref2s,
        "cut1": cut1s,
        "cut2": cut2s,
        "scaffold": ["NNNNNN"]
        * len(df_ref),  # dummy value, not used for CRIfuser, inDelphi, FOREcasT, Lindel
        "random_insert_uplimit": [data_param["random_insert_uplimit"]] * len(df_ref),
        "ob_idx": ob_idxs,
        "ob_val": ob_vals,
        "insert_count": insert_countss,
        "insert_count_long": insert_count_longs,
    })

    ds = ds.train_test_split(
        test_size=data_param["validation_ratio"],
        seed=data_param["seed"],
    )
    ds["validation"] = ds.pop("test")

    return ds


def display_dataset(
    inference: dict,
    train: dict,
    output_dir: pathlib.Path,
    extend: int,
    short_extend: int,
    **kwargs,
) -> None:
    ext1_up = inference["ext1_up"]
    ext1_down = inference["ext1_down"]
    ext2_up = inference["ext2_up"]
    ext2_down = inference["ext2_down"]
    for data_name, data_param in train["datasets"].items():
        ds = get_dataset(output_dir, extend, short_extend, train, data_name)
        for split in ["train", "validation"]:
            for idx, example in enumerate(ds[split]):
                ref1 = example["ref1"]
                ref2 = example["ref2"]
                cut1 = example["cut1"]
                cut2 = example["cut2"]

                ob = np.zeros((
                    data_param["random_insert_uplimit"] + 2,
                    len(ref2) + 1,
                    len(ref1) + 1,
                ))
                ob = ob.flatten()
                ob[example["ob_idx"]] = example["ob_val"]
                ob = ob.reshape(
                    data_param["random_insert_uplimit"] + 2,
                    len(ref2) + 1,
                    len(ref1) + 1,
                ).sum(axis=0)
                ob = ob[
                    cut2 - ext2_up : cut2 + ext2_down, cut1 - ext1_up : cut1 + ext1_down
                ]

                fig = px.imshow(
                    img=ob,
                    x=list(range(-ext1_up, ext1_down)),
                    y=list(range(-ext2_up, ext2_down)),
                    aspect="equal",
                    text_auto=True,
                )
                (output_dir / "draws" / "datasets").mkdir(exist_ok=True, parents=True)
                fig.write_image(
                    output_dir / "draws" / "datasets" / f"{data_name}_{split}_{idx}.pdf"
                )

            sh.pdfunite(
                *[
                    output_dir / "draws" / "datasets" / f"{data_name}_{split}_{idx}.pdf"
                    for idx in range(len(ds[split]))
                ],
                output_dir / "draws" / "datasets" / f"{data_name}_{split}.pdf",
            )
            for idx in range(len(ds[split])):
                (
                    output_dir / "draws" / "datasets" / f"{data_name}_{split}_{idx}.pdf"
                ).unlink()


def train_model(
    train: dict,
    output_dir: pathlib.Path,
    extend: int,
    short_extend: int,
    model_name: str,
    data_name: str,
    **kwargs,
) -> None:
    checkpoint = None
    last_epoch = -1
    for epoch in range(train["num_epochs"] - 1, -1, -1):
        pt_path = (
            output_dir
            / "trains"
            / model_name
            / data_name
            / f"checkpoint-{epoch}"
            / "checkpoint.pt"
        )
        if pt_path.exists():
            checkpoint = torch.load(
                pt_path,
                weights_only=False,
            )
            last_epoch = epoch
            break

    my_generator = MyGenerator(**train["generator"])
    if checkpoint is not None:
        my_generator.load_state_dict(checkpoint["generator"])

    model = eval(model_name)(**train["models"][model_name])
    # Move model to the device before setup optimizer because some optimizers like Adagrad use device information.
    setattr(model, "device", train["device"])
    model.to(model.device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    else:
        my_initializer = MyInitializer(**train["initializer"])
        if hasattr(model, "my_initialize_model"):
            model.my_initialize_model(my_initializer, my_generator)
        else:
            my_initializer(model, my_generator)

    if isinstance(model, torch.nn.Module):
        my_optimizer = MyOptimizer(**train["optimizer"])
        my_optimizer(model)
        my_lr_scheduler = MyLrScheduler(**train["lr_scheduler"])
        my_lr_scheduler(my_optimizer)
        if checkpoint is not None:
            my_optimizer.load_state_dict(checkpoint["optimizer"])
            my_lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

    metrics = {name: eval(name)(**param) for name, param in train["metrics"].items()}

    dataset = get_dataset(output_dir, extend, short_extend, train, data_name)
    train_dataloader = torch.utils.data.DataLoader(
        dataset=dataset["train"],
        batch_size=train["batch_size"],
        collate_fn=lambda examples: examples,
        shuffle=True,
        generator=my_generator.torch_c_rng,
    )
    eval_dataloader = torch.utils.data.DataLoader(
        dataset=dataset["validation"],
        batch_size=train["batch_size"],
        collate_fn=lambda examples: examples,
    )

    logger = config.Logger(
        file=output_dir / "trains" / model_name / data_name / "info.log",
        flag="a",
    )
    expand_data_fold = train["models"][model_name]["expand_data_fold"]
    accumulate_steps = train["models"][model_name]["accumulate_steps"]
    for epoch in tqdm(range(last_epoch + 1, train["num_epochs"])):
        # train
        model.train()
        model.zero_grad()  # optimizer.zero_grad() is different when multiple models share a common optimizer
        train_loss, train_loss_num, grad_norm = 0.0, 0.0, 0.0
        for repeat in tqdm(range(expand_data_fold)):
            for step, examples in tqdm(enumerate(train_dataloader)):
                flatten_step = repeat * len(train_dataloader) + step

                batch = model.data_collator(
                    examples, output_label=True, my_generator=my_generator
                )

                result = model(
                    input=batch["input"],
                    label=batch["label"],
                    my_generator=my_generator,
                )

                result["loss"].backward()
                if (
                    flatten_step + 1
                ) % accumulate_steps == 0 or flatten_step + 1 == expand_data_fold * len(
                    train_dataloader
                ):
                    grad_norm += torch.nn.utils.clip_grad_norm_(
                        parameters=model.parameters(),
                        max_norm=train["clip_value"],
                    ).item()
                    my_optimizer.step()
                    model.zero_grad()

                train_loss += (
                    result["loss"].item()
                    if not isinstance(result["loss"], Number)
                    else result["loss"]
                )
                train_loss_num += (
                    result["loss_num"].item()
                    if not isinstance(result["loss_num"], Number)
                    else result["loss_num"]
                )

        if model_name == "inDelphi":
            model.train_knn(train_dataloader, eval_dataloader, my_generator)

        # eval
        with torch.no_grad():
            if isinstance(model, torch.nn.Module):
                model.eval()
            eval_loss, eval_loss_num = 0.0, 0.0
            for examples in tqdm(eval_dataloader):
                batch = model.data_collator(
                    examples, output_label=True, my_generator=my_generator
                )
                result = model(
                    input=batch["input"],
                    label=batch["label"],
                    my_generator=my_generator,
                )

                eval_loss += (
                    result["loss"].item()
                    if not isinstance(result["loss"], Number)
                    else result["loss"]
                )
                eval_loss_num += (
                    result["loss_num"].item()
                    if not isinstance(result["loss_num"], Number)
                    else result["loss_num"]
                )
                df = model.eval_output(examples, batch, my_generator)
                for metric_name, metric_fun in metrics.items():
                    metric_fun.step(
                        df=df,
                        examples=examples,
                        batch=batch,
                    )

            metric_loss_dict = {
                metric_name: metric_fun.epoch()
                for metric_name, metric_fun in metrics.items()
            }

        # log
        loginfo = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_loss_num": train_loss_num,
            "grad_norm": grad_norm,
            "eval_loss": eval_loss,
            "eval_loss_num": eval_loss_num,
            **metric_loss_dict,
        }

        if isinstance(model, torch.nn.Module):
            loginfo["learning_rate"] = my_lr_scheduler.get_last_lr()[0]
            my_lr_scheduler.step(eval_loss / eval_loss_num)

        (output_dir / "trains" / model_name / data_name).mkdir(
            exist_ok=True, parents=True
        )

        logger(f"{json.dumps(loginfo)}\n")

        # save
        (output_dir / "trains" / model_name / data_name / f"checkpoint-{epoch}").mkdir(
            exist_ok=True, parents=True
        )

        checkpoint = {
            "model": model.state_dict(),
            "generator": my_generator.state_dict(),
        }
        if isinstance(model, torch.nn.Module):
            checkpoint.update({
                "optimizer": my_optimizer.state_dict(),
                "lr_scheduler": my_lr_scheduler.state_dict(),
            })

        torch.save(
            obj=checkpoint,
            f=output_dir
            / "trains"
            / model_name
            / data_name
            / f"checkpoint-{epoch}"
            / "checkpoint.pt",
        )


@torch.no_grad()
def inference_model(
    inference: dict,
    output_dir: pathlib.Path,
    train: dict,
    model_name: str,
    data_name: str,
    metric_name: str,
    infer_df: pd.DataFrame,
) -> pd.DataFrame:
    ext_up = max(
        inference["ext1_up"],
        inference["ext2_up"],
        inference["max_del_size"] + max(2, 3),
    )
    ext_down = max(
        inference["ext1_down"],
        inference["ext2_down"],
        inference["max_del_size"] + max(2, 3),
    )

    df_info = pd.read_json(
        output_dir / "trains" / model_name / data_name / "info.log",
        lines=True,
    )
    best_epoch = df_info[metric_name].idxmin()

    model = eval(model_name)(**train["models"][model_name])
    my_generator = MyGenerator(**train["generator"])
    checkpoint = torch.load(
        output_dir
        / "trains"
        / model_name
        / data_name
        / f"checkpoint-{best_epoch}"
        / "checkpoint.pt",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    my_generator.load_state_dict(checkpoint["generator"])
    setattr(model, "device", train["device"])
    if isinstance(model, torch.nn.Module):
        model.to(model.device)
        model.eval()

    for ref, cut in zip(infer_df["ref"], infer_df["cut"]):
        assert cut >= ext_up, (
            f"sequence upstream to cut should be at least {ext_up} bps"
        )
        assert len(ref) - cut >= ext_down, (
            f"sequence downstream to cut should be at least {ext_down} bps"
        )
    infer_df = infer_df.rename(columns={"ref": "ref1", "cut": "cut1"})
    infer_df["ref2"] = infer_df["ref1"]
    infer_df["cut2"] = infer_df["cut1"]

    inference_dataloader = torch.utils.data.DataLoader(
        dataset=datasets.Dataset.from_pandas(infer_df),
        batch_size=train["batch_size"],
        collate_fn=lambda examples: examples,
    )

    dfs, accum_sample_idx = [], 0
    for examples in inference_dataloader:
        batch = model.data_collator(
            examples, output_label=False, my_generator=my_generator
        )
        df = model.eval_output(examples, batch, my_generator)
        df["sample_idx"] += accum_sample_idx
        accum_sample_idx += len(examples)
        dfs.append(df)

    return pd.concat(dfs).reset_index(drop=True)


def display_predict(
    inference: dict,
    train: dict,
    output_dir: pathlib.Path,
    extend: int,
    short_extend: int,
    model_name: str,
    **kwargs,
):
    ext1_up = inference["ext1_up"]
    ext1_down = inference["ext1_down"]
    ext2_up = inference["ext2_up"]
    ext2_down = inference["ext2_down"]
    for data_name in train["datasets"]:
        ds = get_dataset(output_dir, extend, short_extend, train, data_name)
        for split in ["train", "validation"]:
            refs = []
            cuts = []
            for example in ds[split]:
                ref1 = example["ref1"]
                ref2 = example["ref2"]
                cut1 = example["cut1"]
                cut2 = example["cut2"]
                ref = ref1[:cut1] + ref2[cut2:]
                cut = cut1
                refs.append(ref)
                cuts.append(cut)

            infer_df = pd.DataFrame({"ref": refs, "cut": cuts})
            for metric_name in train["metrics"]:
                infer_out = inference_model(
                    inference,
                    output_dir,
                    train,
                    model_name,
                    data_name,
                    metric_name,
                    infer_df,
                )
                for idx in range(len(infer_df)):
                    proba = (
                        infer_out.query("sample_idx == @idx")
                        .pivot_table(
                            values="proba",
                            index="rpos2",
                            columns="rpos1",
                            fill_value=0,
                        )
                        .reindex(
                            index=range(-ext2_up, ext2_down),
                            columns=range(-ext1_up, ext1_down),
                            fill_value=0,
                        )
                        .to_numpy()
                    )

                    fig = px.imshow(
                        img=proba,
                        x=list(range(-ext1_up, ext1_down)),
                        y=list(range(-ext2_up, ext2_down)),
                        aspect="equal",
                        text_auto=True,
                    )

                    (output_dir / "draws" / "predicts").mkdir(
                        exist_ok=True, parents=True
                    )
                    fig.write_image(
                        output_dir
                        / "draws"
                        / "predicts"
                        / f"{data_name}_{split}_{model_name}_{metric_name}_{idx}.pdf"
                    )

                sh.pdfunite(
                    *[
                        output_dir
                        / "draws"
                        / "predicts"
                        / f"{data_name}_{split}_{model_name}_{metric_name}_{idx}.pdf"
                        for idx in range(len(infer_df))
                    ],
                    output_dir
                    / "draws"
                    / "predicts"
                    / f"{data_name}_{split}_{model_name}_{metric_name}.pdf",
                )
                for idx in range(len(infer_df)):
                    (
                        output_dir
                        / "draws"
                        / "predicts"
                        / f"{data_name}_{split}_{model_name}_{metric_name}_{idx}.pdf"
                    ).unlink()


def load_training_log(train: dict, output_dir: pathlib.Path) -> pd.DataFrame:
    df_slices = []
    for model_name in train["models"]:
        for data_name in train["datasets"]:
            df_slice = pd.read_json(
                output_dir / "trains" / model_name / data_name / "info.log",
                lines=True,
            ).assign(model_name=model_name, data_name=data_name)

            df_slices.append(df_slice)

    df = pd.concat(df_slices, ignore_index=True)

    return df


def track_training(train: dict, output_dir: pathlib.Path, **kwargs):
    df = load_training_log(train, output_dir)
    for data_name in train["datasets"]:
        df_slice = df.query("data_name == @data_name").reset_index(drop=True)
        for metric_name in train["metrics"]:
            fig = px.line(
                df_slice,
                x="epoch",
                y=metric_name,
                color="model_name",
            )

            (output_dir / "draws" / "tracks").mkdir(exist_ok=True, parents=True)
            fig.write_image(
                output_dir / "draws" / "tracks" / f"{data_name}_{metric_name}.pdf"
            )


def compare_best(train: dict, output_dir: pathlib.Path, **kwargs):
    df = load_training_log(train, output_dir)
    for data_name in train["datasets"]:
        df_slice = df.query("data_name == @data_name").reset_index(drop=True)
        for metric_name in train["metrics"]:
            df_best = (
                df_slice.groupby("model_name", as_index=False)[metric_name]
                .min()
                .sort_values(by=metric_name, ignore_index=True)
            )
            fig = px.bar(
                df_best,
                x="model_name",
                y=metric_name,
                title="AsCas12a" if data_name == "AsCpf1" else "LbCas12a",
                labels={
                    "model_name": "model",
                    metric_name: "negative log-likelihood"
                    if metric_name == "GreatestCommonCrossEntropy"
                    else "mean square error",
                },
                template=draw.plotly_template(),
            )

            (output_dir / "draws" / "bests").mkdir(exist_ok=True, parents=True)
            fig.write_image(
                output_dir / "draws" / "bests" / f"{data_name}_{metric_name}.pdf"
            )
