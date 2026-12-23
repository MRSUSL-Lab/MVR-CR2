import argparse
import os
import sys
import warnings

import torch
import torch.distributed as dist
from torch import optim
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler
from tqdm import tqdm

warnings.filterwarnings("ignore")

from config import build_experiment
from dataset import OSMTextImageDataset, make_loader
from model import add_cli_args, load_model
from utils import ckpt_prefix, ckpt_short_hp, r1_ckpt_basename, setup_logging, setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train MCR2-CVG retrieval model")
    add_cli_args(parser, training=True)
    return parser.parse_args()


def relaunch_with_torchrun(nproc):
    if os.environ.get("LOCAL_RANK") is not None:
        return
    argv, skip = [], False
    for arg in sys.argv[1:]:
        if skip:
            skip = False
            continue
        if arg == "--nproc":
            skip = True
            continue
        if arg.startswith("--nproc="):
            continue
        argv.append(arg)
    os.execvp(
        sys.executable,
        [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={nproc}", "--standalone",
            os.path.abspath(__file__), *argv,
        ],
    )


def hyperparam_tag(exp):
    tag = f"{exp.dataset}_lr_{exp.lr}_bs_{exp.batch_size}_expand_{exp.expand}_{exp.img_type}"
    if exp.mcr2:
        tag += f"_mcr2_L{exp.mcr2_latents}_ly{exp.mcr2_layers}_e{exp.mcr2_eta}_a{exp.mcr2_fusion_alpha}"
    if exp.use_slots:
        tag += (
            f"_slots{exp.num_slots}_sw{exp.slot_loss_weight}_dw{exp.slot_div_weight}"
            f"{'_fused' if exp.slot_in_fused_score else ''}"
        )
    return tag


if __name__ == "__main__":
    args = parse_args()
    relaunch_with_torchrun(args.nproc)
    exp = build_experiment(args)
    setup_seed(exp.seed)

    safe_model_name = exp.model.replace("/", "_")
    hyperparams = hyperparam_tag(exp)
    if exp.logging:
        setup_logging(exp.log_dir, safe_model_name, hyperparams)

    dist.init_process_group(backend="nccl", init_method=args.init_method)
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if rank == 0:
        print(
            f"[cfg] {exp.config_name} dataset={exp.dataset} img={exp.img_type} mode={exp.mode} "
            f"mcr2={exp.mcr2} slots={exp.use_slots} K={exp.num_slots} alpha={exp.mcr2_fusion_alpha}"
        )
        print(f"[cfg] images={exp.image_root}")
        print(f"[cfg] train_json={exp.train_json}")
        print(f"[cfg] test_json={exp.test_json}")

    model, preprocessor, evaluate, forward = load_model(exp, checkpoint_path=exp.checkpoint)
    for param in model.parameters():
        param.requires_grad = True
    model.to(device)
    model = DDP(model, device_ids=[local_rank])

    trainset = OSMTextImageDataset(exp.image_root, exp.train_json, preprocessor)
    testset = OSMTextImageDataset(exp.image_root, exp.test_json, preprocessor)
    sampler = DistributedSampler(trainset, rank=rank)
    trainloader = make_loader(trainset, exp, exp.batch_size // dist.get_world_size(), sampler=sampler)
    testloader = make_loader(testset, exp, exp.eval_batch_size)

    if rank == 0:
        print("Train Image Num:", len(trainset))
        print("Test Image Num:", len(testset))

    optimizer = optim.Adam(model.parameters(), lr=exp.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=exp.epochs)
    scaler = GradScaler()

    if rank == 0:
        print("||-------------------ZERO-SHOT--------------------||")
        evaluate(model.module, testloader, device)

    best_r1, best_epoch, checkpoint_path = 0, 0, None
    ckpt_dir = os.path.join(exp.checkpoint_dir, safe_model_name)

    for epoch in range(exp.epochs):
        dist.barrier()
        sampler.set_epoch(epoch)
        model.train()
        total_loss, steps = 0.0, 0
        for batch in tqdm(trainloader, desc=f"Epoch {epoch + 1}/{exp.epochs}", disable=(rank != 0)):
            optimizer.zero_grad()
            with autocast():
                loss = forward(model, batch, device)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            steps += 1
        scheduler.step()

        loss_tensor = torch.tensor(total_loss / max(steps, 1), dtype=torch.float32, device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        if rank == 0:
            print(f"Epoch {epoch + 1}/{exp.epochs}: Loss: {loss_tensor.item() / dist.get_world_size():.4f}")
            r_at_1, _, _ = evaluate(model.module, testloader, device)
            if r_at_1 > best_r1:
                best_r1, best_epoch = r_at_1, epoch
                if exp.logging:
                    os.makedirs(ckpt_dir, exist_ok=True)
                    prefix = ckpt_prefix(exp.expand, exp.mcr2, exp.use_slots)
                    new_path = os.path.join(
                        ckpt_dir,
                        r1_ckpt_basename(prefix, exp.dataset, ckpt_short_hp(exp), best_epoch, best_r1),
                    )
                    torch.save(model.module.state_dict(), new_path)
                    if checkpoint_path and os.path.isfile(checkpoint_path) and checkpoint_path != new_path:
                        os.remove(checkpoint_path)
                    checkpoint_path = new_path
                    print(f"New best model saved with R@1: {best_r1:.2f}% -> {os.path.basename(new_path)}")

    if rank == 0 and checkpoint_path:
        print(f"Best checkpoint: {checkpoint_path}")
