import json
import os

from PIL import Image
from torch.utils.data import DataLoader, Dataset


class OSMTextImageDataset(Dataset):
    def __init__(self, image_root_dirs, json_file_paths, preprocessor):
        roots = image_root_dirs if isinstance(image_root_dirs, list) else [image_root_dirs]
        jsons = json_file_paths if isinstance(json_file_paths, list) else [json_file_paths]
        self.preprocessor = preprocessor
        self.image = []
        self.text = []

        for json_file_path, image_root_dir in zip(jsons, roots):
            with open(json_file_path, "r") as f:
                json_data = json.load(f)
            missing = []
            kept = 0
            for image_name, caption in json_data.items():
                image_path = os.path.join(image_root_dir, image_name)
                if not os.path.isfile(image_path):
                    missing.append(image_path)
                    continue
                self.image.append(image_path)
                self.text.append(caption)
                kept += 1
            if missing:
                print(
                    f"[dataset] {json_file_path}: keep {kept}/{kept + len(missing)} images, "
                    f"skip {len(missing)} missing files under {image_root_dir}"
                )
            if kept == 0:
                raise FileNotFoundError(
                    f"No images found for {json_file_path} under {image_root_dir}. "
                    "Check data.root in config/common.yaml."
                )

    def __len__(self):
        return len(self.text)

    def __getitem__(self, idx):
        image = Image.open(self.image[idx]).convert("RGB")
        text = self.text[idx]
        image_t, text_id = self.preprocessor(image, text)
        return {
            "image": image_t,
            "text": text_id,
            "original_text": text,
            "image_path": self.image[idx],
            "idx": idx,
        }


def make_loader(dataset, exp, batch_size, sampler=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=exp.num_workers,
        shuffle=False,
        sampler=sampler,
        pin_memory=True,
    )
