#!/usr/bin/env python

import os
import pathlib
import sys

os.chdir(os.fspath(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, os.getcwd())

from AI.dataset import MyDataset

if __name__ == "__main__":
    (pathlib.Path(os.environ["HOME"]) / "sdb1" / "CRISPR_AI" / "revise").mkdir(
        exist_ok=True, parents=True
    )
    with open(
        pathlib.Path(os.environ["HOME"])
        / "sdb1"
        / "CRISPR_AI"
        / "revise"
        / "split.csv",
        "w",
    ) as fd:
        fd.write("name,split,num\n")
        fd.flush()
        for name in ["SX_spcas9", "SX_spymac", "SX_ispymac"]:
            ds = MyDataset(
                data_file="AI/dataset/dataset.json.gz",
                name=name,
                test_ratio=0.05,
                validation_ratio=0.05,
                seed=63036,
                random_insert_uplimit=0,
                insert_uplimit=2,
            )()

            for split in ["train", "validation", "test"]:
                num = len(ds[split])
                fd.write(f"{name},{split},{num}\n")
                fd.flush()
