"""Load one experiment yaml and resolve dataset paths."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import yaml

_PKG_DIR = Path(__file__).resolve().parent
_ROOT = _PKG_DIR.parent


class Cfg(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    __setattr__ = dict.__setitem__


def _wrap(obj):
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _fill(obj, mapping):
    if isinstance(obj, str):
        try:
            return obj.format(**mapping)
        except (KeyError, IndexError):
            return obj
    if isinstance(obj, dict):
        return {k: _fill(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, mapping) for v in obj]
    return obj


def _deep_merge(base, override):
    if not isinstance(override, dict):
        return override
    if not isinstance(base, dict):
        return dict(override)
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _abs_output(path):
    p = Path(path)
    return str(p if p.is_absolute() else (_ROOT / p))


def available_configs():
    return sorted(p.stem for p in _PKG_DIR.glob("*.yaml") if p.stem != "common")


def find_config_file(path=None):
    if not path:
        return _PKG_DIR / "common.yaml"
    p = Path(path)
    if p.is_file():
        return p.resolve()
    name = str(path).replace(".yaml", "")
    for candidate in (_PKG_DIR / f"{name}.yaml", _PKG_DIR / name, Path(name)):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Unknown config {path!r}. Use one of: {', '.join(available_configs())}"
    )


def load_raw(path=None):
    cfg_path = find_config_file(path)
    with open(cfg_path, "r") as f:
        raw = yaml.safe_load(f) or {}
    include = raw.pop("include", None)
    if include:
        raw = _deep_merge(load_raw(include), raw)
    return raw


def load_cfg(path=None) -> Cfg:
    raw = load_raw(path)
    data = raw.get("data") or {}
    raw["data"] = _fill(data, {"root": data.get("root", "")})
    out = raw.get("output") or {}
    raw["output"] = {k: _abs_output(v) for k, v in out.items()}
    cfg = _wrap(raw)
    return cfg


def atomic_names(dataset: str):
    name = str(dataset)
    if name.endswith("-mixed"):
        base = name[: -len("-mixed")]
        return [base, f"{base}-photos"]
    return [name]


def _maybe_single(values):
    return values[0] if len(values) == 1 else values


def resolve_data(dataset, img_type, cfg):
    if img_type not in cfg.data.image_suffix:
        raise ValueError(f"Unknown img_type={img_type!r}, expected {list(cfg.data.image_suffix)}")
    names = atomic_names(dataset)
    suffix = cfg.data.image_suffix[img_type]
    roots = [os.path.join(cfg.data.reference, f"{n}-{suffix}") for n in names]
    return {
        "root_dir": _maybe_single(roots),
        "train_json": _maybe_single(
            [os.path.join(cfg.data.annotation, n, cfg.data.splits.train) for n in names]
        ),
        "test_json": _maybe_single(
            [os.path.join(cfg.data.annotation, n, cfg.data.splits.test) for n in names]
        ),
    }


def _pick(args, name, default=None):
    if args is None:
        return default
    value = getattr(args, name, None)
    return default if value is None else value


def build_experiment(args=None):
    cfg_path = _pick(args, "config")
    cfg = load_cfg(cfg_path)
    if "dataset" not in cfg or "img_type" not in cfg:
        raise ValueError(
            "Pick an experiment yaml, e.g. --config newyork_sat. "
            f"Available: {', '.join(available_configs())}"
        )

    dataset = _pick(args, "dataset", cfg.dataset)
    img_type = _pick(args, "img_type", cfg.img_type)
    mode = _pick(args, "mode", cfg.get("mode", "both"))
    if mode not in cfg.modes:
        raise ValueError(f"Unknown mode={mode!r}, expected {list(cfg.modes)}")

    flags = dict(cfg.modes[mode])
    for key in ("mcr2", "use_slots", "slot_in_fused_score"):
        val = _pick(args, key)
        if val is not None:
            flags[key] = val

    train, loss, mcfg = cfg.train, cfg.loss, cfg.model
    mcr2, slots = mcfg.mcr2, mcfg.slots
    data = resolve_data(dataset, img_type, cfg)
    expand = _pick(args, "expand")
    if expand is None:
        expand = bool(mcfg.expand_text)

    return SimpleNamespace(
        config_name=find_config_file(cfg_path).stem if cfg_path else "common",
        dataset=dataset,
        img_type=img_type,
        mode=mode,
        model=_pick(args, "model", mcfg.name),
        expand=expand,
        seed=int(cfg.seed),
        lr=_pick(args, "lr", train.lr),
        batch_size=_pick(args, "batch_size", train.batch_size),
        epochs=_pick(args, "epochs", train.epochs),
        num_workers=int(train.num_workers),
        eval_batch_size=int(train.eval_batch_size),
        logging=_pick(args, "logging", train.save),
        checkpoint=_pick(args, "checkpoint", "") or "",
        mcr2=bool(flags["mcr2"]),
        use_slots=bool(flags["use_slots"]),
        slot_in_fused_score=bool(flags["slot_in_fused_score"]),
        mcr2_latents=_pick(args, "mcr2_latents", mcr2.latents),
        mcr2_layers=_pick(args, "mcr2_layers", mcr2.layers),
        mcr2_heads=_pick(args, "mcr2_heads", mcr2.heads),
        mcr2_eta=_pick(args, "mcr2_eta", mcr2.eta),
        mcr2_fusion_alpha=_pick(args, "mcr2_fusion_alpha", mcr2.fusion_alpha),
        latent_temp=float(mcr2.latent_temp),
        num_slots=_pick(args, "num_slots", slots.num_slots),
        slot_dropout=float(slots.dropout),
        slot_loss_weight=_pick(args, "slot_loss_weight", loss.slot_weight),
        slot_div_weight=_pick(args, "slot_div_weight", loss.diversity_weight),
        slot_fusion_beta=_pick(args, "slot_fusion_beta", slots.fusion_beta),
        eval_branches=_pick(args, "eval_branches", mcfg.eval_branches),
        max_text_len=int(mcfg.max_text_len),
        image_root=data["root_dir"],
        train_json=data["train_json"],
        test_json=data["test_json"],
        checkpoint_dir=cfg.output.checkpoint,
        result_dir=cfg.output.result,
        log_dir=cfg.output.log,
    )
