"""CLIP retrieval model with optional MCR2 latents and concept slots."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mcr2 import MCR2Resampler
from .slots import SlotHead, slot_maxsim_similarity


def _softplus_init(value):
    init = max(float(value), 1e-4)
    return nn.Parameter(torch.tensor(init).expm1().clamp_min(1e-4).log())


class CVGBranchModel(nn.Module):
    def __init__(
        self,
        clip_model,
        use_mcr2=False,
        mcr2_latents=64,
        mcr2_layers=4,
        mcr2_heads=12,
        mcr2_eta=0.1,
        mcr2_fusion_alpha=1.0,
        latent_temp=0.07,
        use_slots=False,
        num_slots=6,
        slot_dropout=0.1,
        slot_loss_weight=0.3,
        slot_div_weight=0.1,
        slot_fusion_beta=0.3,
        slot_in_fused_score=False,
        eval_branches="all",
    ):
        super().__init__()
        if not use_mcr2 and not use_slots:
            raise ValueError("CVGBranchModel requires use_mcr2 and/or use_slots.")

        self.clip = clip_model
        self.use_mcr2 = bool(use_mcr2)
        self.use_slots = bool(use_slots)
        self.latent_temp = latent_temp
        self.slot_loss_weight = slot_loss_weight
        self.slot_div_weight = slot_div_weight
        self.slot_in_fused_score = bool(slot_in_fused_score)
        self.eval_branches = eval_branches
        self.num_slots = num_slots

        embed_dim = clip_model.text_projection.shape[1]
        if self.use_mcr2:
            heads = mcr2_heads
            if embed_dim % heads != 0:
                heads = 12 if embed_dim % 12 == 0 else 8
                print(f"[Branch] Adjusting mcr2_heads {mcr2_heads} -> {heads} for embed_dim={embed_dim}")
            self.mcr2_fusion_logit = _softplus_init(mcr2_fusion_alpha)
            self.resampler = MCR2Resampler(
                dim=embed_dim,
                num_heads=heads,
                num_latents=mcr2_latents,
                num_layers=mcr2_layers,
                eta=mcr2_eta,
            )
        else:
            self.mcr2_fusion_logit = None
            self.resampler = None

        if self.use_slots:
            self.slot_fusion_logit = _softplus_init(slot_fusion_beta)
            self.image_slot_heads = nn.ModuleList(
                [SlotHead(embed_dim, dropout=slot_dropout) for _ in range(num_slots)]
            )
            self.text_slot_heads = nn.ModuleList(
                [SlotHead(embed_dim, dropout=slot_dropout) for _ in range(num_slots)]
            )
        else:
            self.slot_fusion_logit = None
            self.image_slot_heads = None
            self.text_slot_heads = None

    @property
    def logit_scale(self):
        return self.clip.logit_scale

    @property
    def fusion_alpha(self):
        if self.mcr2_fusion_logit is None:
            return torch.tensor(0.0)
        return F.softplus(self.mcr2_fusion_logit)

    @property
    def fusion_beta(self):
        if self.slot_fusion_logit is None:
            return torch.tensor(0.0)
        return F.softplus(self.slot_fusion_logit)

    def encode_text(self, text):
        return self.clip.encode_text(text)

    def encode_image(self, images):
        cls_feat, _ = self.encode_image_branches(images)
        return cls_feat

    def _visual_all_tokens(self, images):
        visual = self.clip.visual
        x = images.type(visual.conv1.weight.dtype)
        x = visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = visual.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls, x], dim=1)
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)
        x = visual.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = visual.ln_post(x)
        if visual.proj is not None:
            x = x @ visual.proj
        return x.float()

    def encode_image_branches(self, images):
        if self.use_mcr2:
            tokens = self._visual_all_tokens(images)
            return tokens[:, 0, :], self.resampler(tokens[:, 1:, :])
        return self.clip.encode_image(images), None

    def encode_slots(self, cls_feat, text_feat):
        if not self.use_slots:
            return None, None
        img_slots = torch.stack([head(cls_feat.float()) for head in self.image_slot_heads], dim=1)
        txt_slots = torch.stack([head(text_feat.float()) for head in self.text_slot_heads], dim=1)
        return img_slots, txt_slots

    @staticmethod
    def multi_vector_similarity(image_latents, text_features, temp=0.07):
        z = F.normalize(image_latents.float(), dim=-1)
        t = F.normalize(text_features.float(), dim=-1)
        sims = torch.einsum("nkd,md->nkm", z, t)
        return temp * torch.logsumexp(sims / temp, dim=1)

    def _resolve_branch_flags(self, branches=None):
        if branches is None:
            branches = self.eval_branches
        if branches == "all":
            return True, self.use_mcr2, self.use_slots and self.slot_in_fused_score

        parts = {p.strip().lower() for p in str(branches).split(",") if p.strip()}
        want_cls = "cls" in parts
        want_mcr2 = "mcr2" in parts and self.use_mcr2
        want_slots = "slots" in parts and self.use_slots
        if not want_cls and not want_mcr2 and not want_slots:
            want_cls = True
        return want_cls, want_mcr2, want_slots

    def similarity(
        self,
        cls_features,
        text_features,
        image_latents=None,
        image_slots=None,
        text_slots=None,
        branches=None,
    ):
        want_cls, want_mcr2, want_slots = self._resolve_branch_flags(branches)
        t = F.normalize(text_features.float(), dim=-1)
        scores = None

        if want_cls:
            scores = F.normalize(cls_features.float(), dim=-1) @ t.t()

        if want_mcr2:
            if image_latents is None:
                raise ValueError("MCR2 branch requested but image_latents is None")
            lat_scores = self.multi_vector_similarity(
                image_latents, text_features, temp=self.latent_temp
            )
            alpha = self.fusion_alpha.to(device=lat_scores.device, dtype=lat_scores.dtype)
            scores = lat_scores * alpha if scores is None else scores + alpha * lat_scores

        if want_slots:
            if image_slots is None or text_slots is None:
                raise ValueError("Slot branch requested but slots are None")
            slot_scores = slot_maxsim_similarity(image_slots, text_slots)
            beta = self.fusion_beta.to(device=slot_scores.device, dtype=slot_scores.dtype)
            scores = slot_scores * beta if scores is None else scores + beta * slot_scores

        return scores

    def forward(self, images, texts):
        cls_feat, latents = self.encode_image_branches(images)
        text_feat = self.encode_text(texts)
        img_slots, txt_slots = self.encode_slots(cls_feat, text_feat)
        return cls_feat, latents, text_feat, img_slots, txt_slots
