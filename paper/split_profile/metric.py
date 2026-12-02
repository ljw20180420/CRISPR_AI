import jsonargparse
import numpy as np
import optuna
import pandas as pd
from common_ai.metric import MyMetricAbstract
from einops import einsum, rearrange
from scipy.stats import entropy

# torch does not import opt_einsum as backend by default. import opt_einsum manually will enable it.
from torch.backends import opt_einsum


def get_observation(
    examples, batch: dict, ext1_up: int, ext1_down: int, ext2_up: int, ext2_down: int
) -> np.ndarray:
    observation = batch["label"]["observation"].cpu().numpy()
    cut1 = np.array([example["cut1"] for example in examples])
    cut2 = np.array([example["cut2"] for example in examples])
    observation = np.stack([
        ob[
            c2 - ext2_up : c2 + ext2_down + 1,
            c1 - ext1_up : c1 + ext1_down + 1,
        ]
        for ob, c1, c2 in zip(observation, cut1, cut2)
    ])

    return observation


def get_proba(
    df: pd.DataFrame,
    ext1_up: int,
    ext1_down: int,
    ext2_up: int,
    ext2_down: int,
    batch_size: int,
) -> np.ndarray:
    # filter out of range data
    df = (
        df.query(
            "rpos1 <= @ext1_down & rpos1 >= -@ext1_up & rpos2 <= @ext2_down & rpos2 >= -@ext2_up"
        )
        .groupby(["sample_idx", "rpos2", "rpos1"], as_index=False)["proba"]
        .sum()
    )

    probas = np.zeros((batch_size, ext2_up + ext2_down + 1, ext1_up + ext1_down + 1))
    probas[
        df["sample_idx"],
        df["rpos2"] + ext2_up,
        df["rpos1"] + ext1_up,
    ] = df["proba"]

    return probas


def step_profile(
    df: pd.DataFrame,
    examples: list,
    batch: dict,
    ext1_up: int,
    ext1_down: int,
    ext2_up: int,
    ext2_down: int,
    mask: np.ndarray,
    profiles: dict,
    fill: float,
    include_fill: bool,
) -> pd.DataFrame:
    batch_size = len(examples)
    observation = get_observation(
        examples, batch, ext1_up, ext1_down, ext2_up, ext2_down
    )
    probas = get_proba(
        df, ext1_up, ext1_down, ext2_up, ext2_down, batch_size=observation.shape[0]
    )
    probas = probas * mask
    probas = probas / rearrange(
        np.maximum(einsum(probas, "b r2 r1 -> b"), np.finfo(np.float64).tiny),
        "b -> b 1 1",
    )

    sizes = []
    losses = []
    loss_nums = []
    for size in profiles:
        rpos1s = profiles[size]["rpos1"]
        rpos2s = profiles[size]["rpos2"]
        iis = np.tile(rpos2s + ext2_up, batch_size)
        jjs = np.tile(rpos1s + ext1_up, batch_size)
        bbs = np.repeat(np.arange(batch_size), len(rpos1s))

        ob_profile = observation[bbs, iis, jjs].reshape(batch_size, -1)

        proba_profile = probas[bbs, iis, jjs].reshape(batch_size, -1)
        log_proba_profile = np.ma.log(proba_profile).filled(fill)

        if include_fill:
            mask_proba_profile = np.ones(log_proba_profile.shape)
        else:
            mask_proba_profile = log_proba_profile != fill

        loss = -einsum(
            mask_proba_profile,
            log_proba_profile,
            ob_profile,
            "b p, b p, b p -> ",
        )
        loss_num = einsum(mask_proba_profile, ob_profile, "b p, b p -> ")

        sizes.append(size)
        losses.append(loss)
        loss_nums.append(loss_num)

    return pd.DataFrame({
        "size": sizes,
        "loss": losses,
        "loss_num": loss_nums,
    })


class GreatestCommonCrossEntropyProfile(MyMetricAbstract):
    def __init__(
        self,
        ext1_up: int,
        ext1_down: int,
        ext2_up: int,
        ext2_down: int,
        max_del_size: int,
    ) -> None:
        """GreatestCommonCrossEntropy arguments.

        Args:
            ext1_up: upstream limit of the resection of the upstream end.
            ext1_down: downstream limit of the templated insertion of the upstream end.
            ext2_up: upstream limit of the templated insertion of the downstream end.
            ext2_down: downstream limit of the resection of the downstream end.
            max_del_size: maximal deletion size.
        """
        self.ext1_up = ext1_up
        self.ext1_down = ext1_down
        self.ext2_up = ext2_up
        self.ext2_down = ext2_down

        FOREcasT_min_del_size = 0
        inDelphi_min_del_size = 1
        Lindel_min_del_size = 1
        min_del_size = max(
            FOREcasT_min_del_size, inDelphi_min_del_size, Lindel_min_del_size
        )

        # max_del_size = min(FOREcasT_max_del_size, inDelphi_max_del_size, Lindel_max_del_size)

        FOREcasT_ext = 0
        inDelphi_ext = 0
        Lindel_ext = 2
        ext = min(FOREcasT_ext, inDelphi_ext, Lindel_ext)

        FOREcasT_max_ins_size = 2
        inDelphi_max_ins_size = 1
        Lindel_max_ins_size = 2
        max_ins_size = min(
            FOREcasT_max_ins_size, inDelphi_max_ins_size, Lindel_max_ins_size
        )

        lefts = np.concatenate(
            [
                np.arange(-DEL_SIZE - ext, ext + 1)
                for DEL_SIZE in range(min_del_size, max_del_size + 1)
            ]
            + [np.arange(1, max_ins_size + 1)]
        )
        rights = np.concatenate(
            [
                np.arange(-ext, DEL_SIZE + ext + 1)
                for DEL_SIZE in range(min_del_size, max_del_size + 1)
            ]
            + [np.zeros(max_ins_size, dtype=int)]
        )
        in_range = (
            (lefts >= -ext1_up)
            & (lefts <= ext1_down)
            & (rights >= -ext2_up)
            & (rights <= ext2_down)
        )
        lefts = lefts[in_range]
        rights = rights[in_range]
        self.mask = np.zeros((ext2_up + ext2_down + 1, ext1_up + ext1_down + 1))
        self.mask[rights + ext2_up, lefts + ext1_up] = 1.0

        self.profiles = {}
        for size in range(-max_del_size, max_ins_size + 1):
            if size == 0:
                continue

            if size > 0:
                self.profiles[size] = {
                    "rpos1": np.array([size]),
                    "rpos2": np.array([0]),
                }
                continue

            rpos1s = []
            rpos2s = []
            for rpos1 in range(size, 1):
                if rpos1 < -ext1_up or rpos1 > ext1_down:
                    continue
                rpos2 = rpos1 - size
                if rpos2 < -ext2_up or rpos2 > ext2_down:
                    continue
                if self.mask[rpos2 + ext2_up, rpos1 + ext1_up] == 1.0:
                    rpos1s.append(rpos1)
                    rpos2s.append(rpos2)

            self.profiles[size] = {
                "rpos1": np.array(rpos1s),
                "rpos2": np.array(rpos2s),
            }

        self.accum_loss_df = pd.DataFrame({
            "size": list(self.profiles.keys()),
        }).assign(
            loss=0,
            loss_num=0,
        )

    def step(self, df: pd.DataFrame, examples: list, batch: dict) -> None:
        loss_df = step_profile(
            df,
            examples,
            batch,
            self.ext1_up,
            self.ext1_down,
            self.ext2_up,
            self.ext2_down,
            self.mask,
            self.profiles,
            fill=-1000.0,
            include_fill=True,
        )

        self.accum_loss_df = self.accum_loss_df.assign(
            loss=lambda df: df["loss"] + loss_df["loss"],
            loss_num=lambda df: df["loss_num"] + loss_df["loss_num"],
        )

    def epoch(self) -> pd.DataFrame:
        accum_loss_df_mean = self.accum_loss_df.assign(
            mean_loss=lambda df: (df["loss"] / df["loss_num"]).where(
                df["loss_num"] > 0, float("inf")
            )
        )

        self.accum_loss_df = pd.DataFrame({
            "size": list(self.profiles.keys()),
        }).assign(
            loss=0,
            loss_num=0,
        )

        return accum_loss_df_mean

    @classmethod
    def hpo(cls, trial: optuna.Trial, cfg: jsonargparse.Namespace) -> None:
        pass


class MSEProfile(GreatestCommonCrossEntropyProfile):
    def step(self, df: pd.DataFrame, examples: list, batch: dict) -> None:
        batch_size = len(examples)

        observation = get_observation(
            examples,
            batch,
            self.ext1_up,
            self.ext1_down,
            self.ext2_up,
            self.ext2_down,
        )

        observation = observation * self.mask
        observation = observation / rearrange(
            np.maximum(einsum(observation, "b r2 r1 -> b"), np.finfo(np.float64).tiny),
            "b -> b 1 1",
        )

        probas = get_proba(
            df,
            self.ext1_up,
            self.ext1_down,
            self.ext2_up,
            self.ext2_down,
            batch_size=batch_size,
        )
        probas = probas * self.mask
        probas = probas / rearrange(
            np.maximum(einsum(probas, "b r2 r1 -> b"), np.finfo(np.float64).tiny),
            "b -> b 1 1",
        )

        sizes = []
        losses = []
        loss_nums = []
        for size in self.profiles:
            rpos1s = self.profiles[size]["rpos1"]
            rpos2s = self.profiles[size]["rpos2"]
            iis = np.tile(rpos2s + self.ext2_up, batch_size)
            jjs = np.tile(rpos1s + self.ext1_up, batch_size)
            bbs = np.repeat(np.arange(batch_size), len(rpos1s))

            ob_profile = observation[bbs, iis, jjs].reshape(batch_size, -1)

            proba_profile = probas[bbs, iis, jjs].reshape(batch_size, -1)

            loss = ((ob_profile - proba_profile) ** 2).mean(axis=1).sum()
            loss_num = batch_size

            sizes.append(size)
            losses.append(loss)
            loss_nums.append(loss_num)

        loss_df = pd.DataFrame({
            "size": sizes,
            "loss": losses,
            "loss_num": loss_nums,
        })

        self.accum_loss_df = self.accum_loss_df.assign(
            loss=lambda df: df["loss"] + loss_df["loss"],
            loss_num=lambda df: df["loss_num"] + loss_df["loss_num"],
        )
