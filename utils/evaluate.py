"""Retrieval evaluation: encode, score, R@K / geo metrics."""

import csv
import json
import os
import re
from math import atan2, cos, radians, sin, sqrt

import numpy as np
import torch
from tqdm import tqdm
from unidecode import unidecode

_CJK_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]+"
)


def _csv_english(text):
    """Keep the caption in English; romanize leftover Chinese/Japanese sign text."""
    if not text:
        return text

    def _romanize(match):
        return unidecode(match.group(0)).strip()

    cleaned = _CJK_RE.sub(_romanize, str(text))
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def haversine(lat1, lon1, lat2, lon2):
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 6371 * 2 * atan2(sqrt(a), sqrt(1 - a))


def extract_lat_lon(filename):
    match = re.match(r"([-+]?[0-9]*\.?[0-9]+),([-+]?[0-9]*\.?[0-9]+)", os.path.basename(filename))
    return float(match.group(1)), float(match.group(2))


def _empty_metrics():
    return {"R@1": 0, "R@5": 0, "R@10": 0, "L@50": 0, "L@100": 0, "L@150": 0, "Deviation": 0, "Count": 0}


def _average(metrics):
    count = metrics["Count"]
    if count == 0:
        return metrics
    return {
        "R@1": metrics["R@1"] / count * 100,
        "R@5": metrics["R@5"] / count * 100,
        "R@10": metrics["R@10"] / count * 100,
        "L@50": metrics["L@50"] / count * 100,
        "L@100": metrics["L@100"] / count * 100,
        "L@150": metrics["L@150"] / count * 100,
        "Deviation": metrics["Deviation"] / count,
        "Count": count,
    }


def _print_block(title, metrics, show_num=False):
    print(f"\n{title}:")
    print(f"R@1: {metrics['R@1']:.2f}%")
    print(f"R@5: {metrics['R@5']:.2f}%")
    print(f"R@10: {metrics['R@10']:.2f}%")
    print(f"Avg Deviation: {metrics['Deviation']:.2f} km")
    print(f"L@50: {metrics['L@50']:.2f}%")
    print(f"L@100: {metrics['L@100']:.2f}%")
    print(f"L@150: {metrics['L@150']:.2f}%")
    if show_num:
        print(f"Num: {metrics['Count']}")


def _encode(model, dataloader, device):
    cls_list, latents_list, text_list = [], [], []
    img_slots_list, txt_slots_list = [], []
    filenames, texts = [], []
    branched = hasattr(model, "similarity")

    print(
        "Calculating branch features..."
        if branched
        else "Calculating image and text features..."
    )
    for batch in tqdm(dataloader, desc="Processing images and texts"):
        images = batch["image"].to(device)
        text_ids = batch["text"].to(device)
        with torch.no_grad():
            if branched:
                cls_feat, latents, text_feat, img_slots, txt_slots = model(images, text_ids)
                cls_list.append(cls_feat.cpu())
                text_list.append(text_feat.cpu())
                if latents is not None:
                    latents_list.append(latents.cpu())
                if img_slots is not None:
                    img_slots_list.append(img_slots.cpu())
                    txt_slots_list.append(txt_slots.cpu())
            else:
                cls_list.append(model.encode_image(images).cpu())
                text_list.append(model.encode_text(text_ids).cpu())
        filenames.extend(batch["image_path"])
        texts.extend(batch["original_text"])

    feats = {
        "cls": torch.cat(cls_list, dim=0),
        "text": torch.cat(text_list, dim=0),
        "latents": torch.cat(latents_list, dim=0) if latents_list else None,
        "img_slots": torch.cat(img_slots_list, dim=0) if img_slots_list else None,
        "txt_slots": torch.cat(txt_slots_list, dim=0) if txt_slots_list else None,
        "filenames": filenames,
        "texts": texts,
        "branched": branched,
    }
    return feats


def _similarity(model, feats):
    if not feats["branched"]:
        image = feats["cls"] / feats["cls"].norm(dim=-1, keepdim=True)
        text = feats["text"] / feats["text"].norm(dim=-1, keepdim=True)
        return image @ text.t()

    n_img = feats["cls"].shape[0]
    rows = []
    with torch.no_grad():
        for start in range(0, n_img, 256):
            end = min(start + 256, n_img)
            rows.append(
                model.similarity(
                    feats["cls"][start:end],
                    feats["text"],
                    image_latents=None if feats["latents"] is None else feats["latents"][start:end],
                    image_slots=None if feats["img_slots"] is None else feats["img_slots"][start:end],
                    text_slots=feats["txt_slots"],
                ).detach()
            )
    return torch.cat(rows, dim=0)


def cal_score(similarities, filenames, texts, output_csv_path=None, output_metrics_path=None, m=100):
    overall, panorama, single = _empty_metrics(), _empty_metrics(), _empty_metrics()
    coords = [extract_lat_lon(name) for name in filenames]
    top_k_records = []
    print("Calculating R@1, R@5, R@10...")

    for i, query_name in enumerate(filenames):
        original_lat, original_lon = coords[i]
        distances = [
            (haversine(original_lat, original_lon, lat, lon), j)
            for j, (lat, lon) in enumerate(coords)
        ]
        distances.sort(key=lambda x: x[0])
        closest_indices = [idx for _, idx in distances[:m]]
        sim = similarities[closest_indices, i].cpu().numpy()
        sorted_indices = np.argsort(-sim)
        best_matches = [os.path.basename(filenames[closest_indices[idx]]) for idx in sorted_indices]
        original_image_name = os.path.basename(query_name)
        best_matches = list(dict.fromkeys(best_matches))

        if best_matches[0] == original_image_name:
            deviation = 0
        else:
            lat_match, lon_match = extract_lat_lon(filenames[closest_indices[sorted_indices[0]]])
            deviation = haversine(original_lat, original_lon, lat_match, lon_match)

        is_pano = len(query_name.split("_")) > 2
        for metrics in (overall, panorama if is_pano else single):
            metrics["Count"] += 1
            metrics["Deviation"] += deviation
            metrics["L@50"] += int(deviation <= 0.05)
            metrics["L@100"] += int(deviation <= 0.1)
            metrics["L@150"] += int(deviation <= 0.15)
            metrics["R@1"] += int(best_matches[0] == original_image_name)
            metrics["R@5"] += int(original_image_name in best_matches[:5])
            metrics["R@10"] += int(original_image_name in best_matches[:10])

        top_k_records.append({
            "original_image": original_image_name,
            "text": texts[i],
            "top_5_matches": best_matches[:5],
            "label": best_matches[0] == original_image_name,
        })

    overall, panorama, single = _average(overall), _average(panorama), _average(single)
    _print_block("Overall Results", overall)
    _print_block("Panorama Results", panorama, show_num=True)
    _print_block("Single-View Results", single, show_num=True)

    if output_metrics_path:
        with open(output_metrics_path, "w") as metrics_file:
            for title, block in (
                ("Overall Results", overall),
                ("Panorama Results", panorama),
                ("Single-View Results", single),
            ):
                metrics_file.write(f"{title}:\n")
                for key, value in block.items():
                    metrics_file.write(
                        f"{key}: {value:.2f}\n" if isinstance(value, float) else f"{key}: {value}\n"
                    )
                metrics_file.write("\n")
        print(f"Metrics saved to {output_metrics_path}")

    if output_csv_path:
        with open(output_csv_path, "w", newline="") as csvfile:
            writer = csv.DictWriter(
                csvfile, fieldnames=["original_image", "text", "top_5_matches", "label"]
            )
            writer.writeheader()
            for record in top_k_records:
                writer.writerow({
                    "original_image": record["original_image"],
                    "text": _csv_english(record["text"]),
                    "top_5_matches": json.dumps(record["top_5_matches"]),
                    "label": record["label"],
                })
        print(f"Top 5 matching information saved to {output_csv_path}")

    return overall["R@1"], overall["R@5"], overall["R@10"]


def evaluate(model, dataloader, device, output_csv_path=None, output_metrics_path=None):
    model.to(device)
    model.eval()
    feats = _encode(model, dataloader, device)
    similarities = _similarity(model, feats)
    return cal_score(
        similarities, feats["filenames"], feats["texts"], output_csv_path, output_metrics_path
    )
