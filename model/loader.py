"""Load CLIP-L/14@336 and optionally wrap it with MCR2 / slots."""

import os

import clip
import torch

from utils import interpolate_pos_embedding
from utils.evaluate import evaluate
from utils.trainer import train_forward

from .cvg import CVGBranchModel

_CLIP_ARCH = {
    "clip-l/14@336": "ViT-L/14@336px",
    "clip-b/16": "ViT-B/16",
}


def _expand_clip_text(model, max_text_len):
    model.positional_embedding = torch.nn.Parameter(
        interpolate_pos_embedding(model.positional_embedding, max_text_len)
    )
    mask = torch.empty(max_text_len, max_text_len)
    mask.fill_(float("-inf"))
    mask.triu_(1)
    for block in model.transformer.resblocks:
        block.attn_mask = mask
    print("New Position Embedding Shape:", model.positional_embedding.shape)


def _load_checkpoint(model, checkpoint_path):
    if not checkpoint_path:
        return
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at {checkpoint_path}. Using default model parameters.")
        return
    print(f"Loading model parameters from {checkpoint_path}...")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(model, CVGBranchModel):
        wrapped = any(
            k.startswith("clip.") or k.startswith("resampler.") or k.startswith("image_slot")
            for k in state_dict
        )
        if wrapped:
            msg = model.load_state_dict(state_dict, strict=False)
        else:
            msg = model.clip.load_state_dict(state_dict, strict=False)
            print("Loaded plain CLIP weights into CVGBranchModel.clip.")
    else:
        msg = model.load_state_dict(state_dict, strict=False)
    print(msg)


def load_model(exp, checkpoint_path=""):
    name = exp.model.lower()
    if name not in _CLIP_ARCH:
        raise ValueError(f"Unsupported model {exp.model!r}. Use CLIP-L/14@336.")

    model, preprocess = clip.load(_CLIP_ARCH[name], device="cpu")
    model = model.float()
    print("Text Pos Emb:", model.positional_embedding.shape)
    if exp.expand:
        _expand_clip_text(model, exp.max_text_len)

    ctx = exp.max_text_len if exp.expand else 77

    def preprocessor(image, text):
        image = preprocess(image)
        text_id = clip.tokenize(text, context_length=ctx, truncate=True).squeeze(0)
        return image, text_id

    if exp.mcr2 or exp.use_slots:
        model = CVGBranchModel(
            model,
            use_mcr2=exp.mcr2,
            mcr2_latents=exp.mcr2_latents,
            mcr2_layers=exp.mcr2_layers,
            mcr2_heads=exp.mcr2_heads,
            mcr2_eta=exp.mcr2_eta,
            mcr2_fusion_alpha=exp.mcr2_fusion_alpha,
            latent_temp=exp.latent_temp,
            use_slots=exp.use_slots,
            num_slots=exp.num_slots,
            slot_dropout=exp.slot_dropout,
            slot_loss_weight=exp.slot_loss_weight,
            slot_div_weight=exp.slot_div_weight,
            slot_fusion_beta=exp.slot_fusion_beta,
            slot_in_fused_score=exp.slot_in_fused_score,
            eval_branches=exp.eval_branches,
        )
        print(
            f"[Branch] mcr2={exp.mcr2} slots={exp.use_slots} "
            f"slot_in_fused={exp.slot_in_fused_score} eval_branches={exp.eval_branches}"
        )
        if exp.mcr2:
            print(
                f"[MCR2] latents={exp.mcr2_latents}, layers={exp.mcr2_layers}, "
                f"heads={exp.mcr2_heads}, eta={exp.mcr2_eta}, alpha≈{exp.mcr2_fusion_alpha}"
            )
        if exp.use_slots:
            print(
                f"[Slots] K={exp.num_slots}, slot_w={exp.slot_loss_weight}, "
                f"div_w={exp.slot_div_weight}, beta≈{exp.slot_fusion_beta}"
            )

    print(f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    _load_checkpoint(model, checkpoint_path)
    return model, preprocessor, evaluate, train_forward
