"""CLI flags. Defaults are None so the experiment yaml wins unless overridden."""

import argparse


def add_cli_args(parser, training=False):
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Experiment yaml: newyork_sat | newyork_osm | brisbane_sat | brisbane_osm | tokyo_sat | tokyo_osm",
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--img_type", choices=["sat", "osm"], default=None)
    parser.add_argument("--mode", choices=["baseline", "slots", "mcr2", "both"], default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--expand", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--eval_branches", type=str, default=None)
    parser.add_argument("--mcr2", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mcr2_latents", type=int, default=None)
    parser.add_argument("--mcr2_layers", type=int, default=None)
    parser.add_argument("--mcr2_heads", type=int, default=None)
    parser.add_argument("--mcr2_eta", type=float, default=None)
    parser.add_argument("--mcr2_fusion_alpha", type=float, default=None)
    parser.add_argument("--use_slots", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--num_slots", type=int, default=None)
    parser.add_argument("--slot_loss_weight", type=float, default=None)
    parser.add_argument("--slot_div_weight", type=float, default=None)
    parser.add_argument("--slot_fusion_beta", type=float, default=None)
    parser.add_argument("--slot_in_fused_score", action=argparse.BooleanOptionalAction, default=None)
    if training:
        parser.add_argument("--lr", type=float, default=None)
        parser.add_argument("--batch_size", type=int, default=None)
        parser.add_argument("--epochs", type=int, default=None)
        parser.add_argument("--nproc", type=int, default=1)
        parser.add_argument("--logging", action=argparse.BooleanOptionalAction, default=None)
        parser.add_argument("--init_method", default="env://")
    return parser
