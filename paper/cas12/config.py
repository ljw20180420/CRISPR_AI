import ast
import os
import pathlib
import sys
from typing import Literal


class Logger:
    def __init__(self, file: os.PathLike, flag: Literal["w", "a"]) -> None:
        self.file = pathlib.Path(os.fspath(file))
        if self.file.exists():
            print(f"WARNING: {self.file} exists", file=sys.stderr)
        self.flag = flag

    def __call__(self, content: str) -> None:
        with open(self.file, self.flag) as fd:
            fd.write(content)
            fd.flush()


def set_key_val(cfg: dict, key: str, val) -> dict:
    scfg = cfg
    kps = key.strip().split(".")
    for idx, kp in enumerate(kps):
        assert kp in scfg, "Unknown key"
        if idx + 1 == len(kps):
            scfg[kp] = val
        else:
            scfg = scfg[kp]

    return cfg


def cas12(**kwargs) -> dict:
    cfg = {
        "output_dir": pathlib.Path(os.environ["HOME"])
        / "sdb1"
        / "CRISPR_AI"
        / "revise"
        / "cas12",
        "SRP": "SRP075607",
        "primer_file": "https://static-content.springer.com/esm/art%3A10.1038%2Fnbt.3620/MediaObjects/41587_2016_BFnbt3620_MOESM39_ESM.xlsx",
        "extend": 150,
        "short_extend": 30,
        "twobit": pathlib.Path(os.environ["HOME"])
        / "sdb1"
        / "ucsc"
        / "hubs"
        / "myHub"
        / "lhg19"
        / "lhg19.2bit",
        "black_list_sites": [
            "DNMT1_site_3",
            "DNMT1_site_7",
            "DNMT1_site_3_d1",
            "DNMT1_site_7_d0",
        ],
        "inference": {
            "ext1_up": 25,
            "ext1_down": 6,
            "ext2_up": 6,
            "ext2_down": 25,
            "max_del_size": 44,
        },
        "train": {
            "trial_name": "revise",
            "batch_size": 100,
            "num_epochs": 63,
            "last_epoch": -1,
            "clip_value": 1.0,
            "device": "cuda",
            "generator": {"seed": 63036},
            "initializer": {"name": "kaiming_uniform_"},
            "optimizer": {
                "name": "AdamW",
                "learning_rate": 0.0001,
                "weight_decay": 0.0,
            },
            "lr_scheduler": {
                "name": "CosineAnnealingWarmRestarts",
                "warmup_epochs": 3,
                "period_epochs": 30,
            },
            "metrics": {
                "GreatestCommonCrossEntropy": {
                    "ext1_up": 25,
                    "ext1_down": 6,
                    "ext2_up": 6,
                    "ext2_down": 25,
                    "max_del_size": 44,
                },
                "MSE": {
                    "ext1_up": 25,
                    "ext1_down": 6,
                    "ext2_up": 6,
                    "ext2_down": 25,
                    "max_del_size": 44,
                },
            },
            "datasets": {
                "AsCpf1": {
                    "data_file": "XXXXXXXXXXXXXXXXXX",
                    "name": "AsCpf1",
                    "validation_ratio": 0.2,
                    "seed": 63036,
                    "random_insert_uplimit": 0,
                    "insert_uplimit": 2,
                },
                "LbCpf1": {
                    "data_file": "XXXXXXXXXXXXXXXXXX",
                    "name": "LbCpf1",
                    "validation_ratio": 0.2,
                    "seed": 63036,
                    "random_insert_uplimit": 0,
                    "insert_uplimit": 2,
                },
            },
            "models": {
                "CRIfuser": {
                    "expand_data_fold": 1000,
                    "accumulate_steps": 4,
                    "ext1_up": 25,
                    "ext1_down": 6,
                    "ext2_up": 6,
                    "ext2_down": 25,
                    "max_micro_homology": 7,
                    "loss_weights": {
                        "importance_sample_negative_ELBO": 1.0,
                        "non_sample_CE": 1.0,
                    },
                    "unet_channels": [
                        32,
                        64,
                        96,
                        64,
                        32,
                    ],
                    "noise_scheduler": "linear",
                    "noise_timesteps": 20,
                    "cosine_factor": 0.008,
                    "exp_scale": 5.0,
                    "exp_base": 5.0,
                    "uniform_scale": 1.0,
                    "eval_output_step": 1,
                    "eval_output_batch_size": 1,
                    "autocast": False,
                },
                "inDelphi": {
                    "expand_data_fold": 1,
                    "accumulate_steps": 1,
                    "max_del_size": 44,
                    "mid_dim": 16,
                },
                "FOREcasT": {
                    "expand_data_fold": 1,
                    "accumulate_steps": 1,
                    "max_del_size": 44,
                    "reg_const": 0.01,
                    "i1_reg_const": 0.01,
                },
                "Lindel": {
                    "expand_data_fold": 1,
                    "accumulate_steps": 1,
                    "max_del_size": 44,
                    "mh_len": 4,
                    "reg_mode": "l2",
                    "reg_const": 0.01,
                },
            },
        },
    }

    for key, val in kwargs.items():
        cfg = set_key_val(cfg, key, val)

    return cfg


def smart_cast(val: str):
    assert isinstance(val, str), "Not string"
    try:
        return ast.literal_eval(val.strip())
    except (ValueError, SyntaxError):
        return val


def cli_parser(args: list[str]) -> dict:
    kwargs = {}
    for arg in args:
        key, val = arg.strip().split("=")
        kwargs[key.strip()] = smart_cast(val.strip())

    return kwargs
