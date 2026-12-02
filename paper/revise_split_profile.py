#!/usr/bin/env python

import os
import pathlib
import sys

os.chdir(os.fspath(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, os.getcwd())

from split_profile import draw, get_dataset_split_num, get_profile_wise_accuracy

if __name__ == "__main__":
    # get_dataset_split_num()

    # for model_name in ["Lindel", "inDelphi", "FOREcasT", "CRIfuser"]:
    #     for data_name in ["SX_spcas9", "SX_spymac", "SX_ispymac"]:
    #         for metric_name in ["GreatestCommonCrossEntropy", "MSE"]:
    #             get_profile_wise_accuracy(model_name, data_name, metric_name)

    draw.compare_model_profile(max_del_size=25)
