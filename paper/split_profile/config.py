from typing import Literal


def model_config() -> dict:
    return {
        "CRIfuser": {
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
            "max_del_size": 44,
            "mid_dim": 16,
        },
        "FOREcasT": {
            "max_del_size": 44,
            "reg_const": 0.01,
            "i1_reg_const": 0.01,
        },
        "Lindel": {
            "max_del_size": 44,
            "mh_len": 4,
            "reg_mode": "l2",
            "reg_const": 0.01,
        },
    }
