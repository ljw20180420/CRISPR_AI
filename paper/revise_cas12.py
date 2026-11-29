#!/usr/bin/env python
import os
import pathlib
import sys

import sh

os.chdir(os.fspath(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, os.getcwd())

from cas12 import align, config, download, train

if __name__ == "__main__":
    cfg = config.cas12()

    # download.download_metadata(cfg)
    # download.download_SRR(cfg)
    # align.get_references(cfg)
    # align.split_fastq_to_target_sites(cfg)
    # align.collect_rearr_input(cfg)
    # align.align_by_rearr(cfg)

    # train.display_dataset(cfg)

    # if (cfg["output_dir"] / "trains").exists():
    #     sh.rm(r=cfg["output_dir"] / "trains")
    # for model_name in cfg["train"]["models"]:
    #     for data_name in cfg["train"]["datasets"]:
    #         train.train_model(cfg, model_name, data_name)

    if (cfg["output_dir"] / "trains" / "CRIfuser").exists():
        sh.rm(r=cfg["output_dir"] / "trains" / "CRIfuser")
    train.train_model(cfg, "CRIfuser", "AsCpf1")
    train.train_model(cfg, "CRIfuser", "LbCpf1")

    # for model_name in cfg["train"]["models"]:
    #     train.display_predict(cfg, model_name)

    # train.display_predict(cfg, model_name="CRIfuser")

    # train.compare_models(cfg)

    # predict.predict_by_AI_models(cfg)
    # predict.get_metrics(cfg)
