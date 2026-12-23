"""Logging, seed, positional embeddings, checkpoint naming."""

import logging
import os
import random
import re
import sys

import numpy as np
import torch
from torch.nn import functional as F


class PrintLogger(object):
    def __init__(self, logger):
        self.logger = logger
        self.terminal = sys.stdout

    def write(self, message):
        if message.strip() != "":
            self.logger.info(message.strip())

    def flush(self):
        pass


def setup_logging(logdir, safe_model_name, hyperparams):
    log_dir = os.path.join(logdir, safe_model_name)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{hyperparams}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )
    sys.stdout = PrintLogger(logging.getLogger())


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def interpolate_pos_embedding(pos_embedding, new_seq_len):
    pos_embedding = pos_embedding.unsqueeze(0).permute(0, 2, 1)
    pos_embedding = F.interpolate(pos_embedding, size=new_seq_len, mode="linear", align_corners=False)
    return pos_embedding.permute(0, 2, 1).squeeze(0)


R1_PREFIX_RE = re.compile(r"^R1-([0-9.]+)_")
R1_SUFFIX_RE = re.compile(r"^(.+_epoch\d+)_([0-9.]+)\.pth$")


def parse_r1_from_ckpt(name):
    basename = os.path.basename(name)
    m = R1_PREFIX_RE.match(basename) or R1_SUFFIX_RE.match(basename)
    if not m:
        return None
    try:
        return float(m.group(1) if m.re is R1_PREFIX_RE else m.group(2))
    except ValueError:
        return None


def ckpt_prefix(expand, mcr2=False, use_slots=False):
    tags = []
    if mcr2:
        tags.append("mcr2")
    if use_slots:
        tags.append("slots")
    base = "long_model" if expand else "model"
    return "_".join(tags + [base]) if tags else base


def ckpt_short_hp(exp):
    short_hp = f"{exp.lr}_{exp.batch_size}_{exp.img_type}"
    if exp.mcr2:
        short_hp += f"_a{exp.mcr2_fusion_alpha}_L{exp.mcr2_latents}"
    if exp.use_slots:
        short_hp += f"_s{exp.num_slots}"
    return short_hp


def r1_ckpt_basename(prefix, version, short_hyperparams, epoch, r1):
    return f"{prefix}_{version}_{short_hyperparams}_epoch{epoch}_{r1:.2f}.pth"


def find_checkpoint(checkpoint_dir, version, expand, img_type, mcr2=False, use_slots=False):
    prefix = ckpt_prefix(expand, mcr2=mcr2, use_slots=use_slots)
    pattern = re.compile(
        rf"(?:R1-[0-9.]+_)?{re.escape(prefix)}_{re.escape(version)}_.*{re.escape(img_type)}.*\.pth$"
    )
    matching = [ckpt for ckpt in os.listdir(checkpoint_dir) if pattern.match(ckpt)]
    if not matching:
        raise FileNotFoundError(
            f"No checkpoint found for version={version}, img_type={img_type}, "
            f"mcr2={mcr2}, slots={use_slots} in {checkpoint_dir}"
        )

    def sort_key(name):
        r1 = parse_r1_from_ckpt(name)
        return (r1 is not None, r1 if r1 is not None else -1.0, name)

    matching.sort(key=sort_key, reverse=True)
    chosen = matching[0]
    r1 = parse_r1_from_ckpt(chosen)
    if r1 is not None:
        print(f"Auto-selected best checkpoint R@1={r1:.2f}% -> {chosen}")
    else:
        print(f"Auto-selected checkpoint -> {chosen}")
    return chosen
