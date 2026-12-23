"""Training forwards. Each returns a scalar loss."""

import torch
import torch.distributed as dist

from model.slots import info_nce_from_logits, slot_diversity_loss, slot_maxsim_similarity


def gather_tensor(tensor):
    tensor = tensor.contiguous()
    world_size = dist.get_world_size()
    with torch.no_grad():
        gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(gather_list, tensor)
    for rank in range(world_size):
        gather_list[rank] = tensor
    return torch.cat(gather_list, dim=0)


def train_forward(model, batch, device):
    images = batch["image"].to(device)
    texts = batch["text"].to(device)
    core = model.module

    if not hasattr(core, "similarity"):
        image_features = core.encode_image(images)
        text_features = core.encode_text(texts)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = core.logit_scale.exp() * gather_tensor(image_features) @ gather_tensor(text_features).t()
        return info_nce_from_logits(logits)

    cls_feat, latents, text_feat, img_slots, txt_slots = core(images, texts)
    all_cls = gather_tensor(cls_feat)
    all_text = gather_tensor(text_feat)
    all_latents = gather_tensor(latents) if latents is not None else None
    all_img_slots = gather_tensor(img_slots) if img_slots is not None else None
    all_txt_slots = gather_tensor(txt_slots) if txt_slots is not None else None

    logit_scale = core.logit_scale.exp()
    scores = core.similarity(
        all_cls,
        all_text,
        image_latents=all_latents,
        image_slots=all_img_slots,
        text_slots=all_txt_slots,
        branches="all",
    )
    loss = info_nce_from_logits(logit_scale * scores)
    if core.use_slots and img_slots is not None:
        slot_sim = slot_maxsim_similarity(all_img_slots, all_txt_slots)
        loss = loss + core.slot_loss_weight * info_nce_from_logits(logit_scale * slot_sim)
        loss = loss + core.slot_div_weight * (
            slot_diversity_loss(img_slots) + slot_diversity_loss(txt_slots)
        )
    return loss
