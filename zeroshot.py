import argparse
import os
import warnings

import torch

warnings.filterwarnings("ignore")

from config import build_experiment
from dataset import OSMTextImageDataset, make_loader
from model import add_cli_args, load_model
from utils import find_checkpoint, setup_seed

device = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MCR2-CVG retrieval model")
    add_cli_args(parser, training=False)
    return parser.parse_args()


def resolve_checkpoint(exp):
    name = exp.checkpoint
    model_dir = os.path.join(exp.checkpoint_dir, exp.model.replace("/", "_"))
    if not name:
        name = find_checkpoint(
            model_dir, exp.dataset, exp.expand, exp.img_type,
            mcr2=exp.mcr2, use_slots=exp.use_slots,
        )
    if os.path.isfile(name):
        return name
    return os.path.join(model_dir, name)


if __name__ == "__main__":
    args = parse_args()
    exp = build_experiment(args)
    setup_seed(exp.seed)

    print(
        f"[cfg] dataset={exp.dataset} img={exp.img_type} mode={exp.mode} "
        f"mcr2={exp.mcr2} slots={exp.use_slots} K={exp.num_slots} alpha={exp.mcr2_fusion_alpha}"
    )
    print(f"[cfg] images={exp.image_root}")
    print(f"[cfg] test_json={exp.test_json}")

    checkpoint_path = resolve_checkpoint(exp)
    print(f"Eval checkpoint: {checkpoint_path}")

    model, preprocessor, evaluate, _ = load_model(exp, checkpoint_path=checkpoint_path)
    dataset = OSMTextImageDataset(exp.image_root, exp.test_json, preprocessor)
    dataloader = make_loader(dataset, exp, exp.eval_batch_size)
    print("Test Image Num:", len(dataset))

    result_dir = os.path.join(exp.result_dir, exp.model.replace("/", "_"))
    os.makedirs(result_dir, exist_ok=True)
    ckpt_name = os.path.basename(checkpoint_path)
    evaluate(
        model, dataloader, device,
        os.path.join(result_dir, f"{ckpt_name}.csv"),
        os.path.join(result_dir, f"{ckpt_name}_metric.csv"),
    )
