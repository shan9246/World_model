# motion_regression_dataset.py

import os
import glob
import torch
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import random
import matplotlib.pyplot as plt

class MotionRegressionDataset(Dataset):
    """
    Loads:
      - Image pair (Img 1, Img 2)
      - Relative 6-DoF motion:
        [Tx_diff, Ty_diff, Tz_diff, Rx_diff, Ry_diff, Rz_diff]
    """

    def __init__(self, csv_base_dir, image_base_dir, split="train"):
        assert split in ["train", "val", "test"]

        split_map = {
            "train": "_P_TR.csv",
            "val": "_P_VAL.csv",
            "test": "_P_TE.csv"
        }

        self.samples = []

        csv_files = glob.glob(
            os.path.join(csv_base_dir, f"*{split_map[split]}")
        )

        for csv_path in csv_files:
            csv_name = os.path.basename(csv_path)

            # FIRST 6 CHARACTERS → SUBJECT ID (as per your structure)
            subject_id = csv_name[:6]

            img_dir = os.path.join(image_base_dir, subject_id)
            if not os.path.isdir(img_dir):
                continue

            df = pd.read_csv(csv_path)

            for _, row in df.iterrows():
                self.samples.append({
                    "img_dir": img_dir,
                    "img1": row["Img1"],
                    "img2": row["Img2"],
                    "gt": torch.tensor(
                        [
                            row["Tx_diff"],
                            row["Ty_diff"],
                            row["Tz_diff"],
                            row["Rx_diff"],
                            row["Ry_diff"],
                            row["Rz_diff"]
                        ],
                        dtype=torch.float32
                    )
                })

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # grayscale USG
        ])

    def __len__(self):
        return len(self.samples)

    def _load_image(self, img_path):
        img = Image.open(img_path).convert("L")
        return self.transform(img)

    def __getitem__(self, idx):
        s = self.samples[idx]

        img1_path = os.path.join(s["img_dir"], s["img1"])
        img2_path = os.path.join(s["img_dir"], s["img2"])

        img1 = self._load_image(img1_path)   # [1, 224, 224]
        img2 = self._load_image(img2_path)   # [1, 224, 224]

        return {
            "img1": img1,
            "img2": img2,
            "gt": s["gt"],
            "img1_name": s["img1"],
            "img2_name": s["img2"]
        }


def show_random_sample(dataset, split_name=""):
    idx = random.randint(0, len(dataset) - 1)
    sample = dataset[idx]

    img1 = sample["img1"][0].numpy()
    img2 = sample["img2"][0].numpy()
    gt = sample["gt"]

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))

    ax[0].imshow(img1, cmap="gray")
    ax[0].set_title(f"Image 1\n{sample['img1_name']}")
    ax[0].axis("off")

    ax[1].imshow(img2, cmap="gray")
    ax[1].set_title(f"Image 2\n{sample['img2_name']}")
    ax[1].axis("off")

    plt.suptitle(
        f"{split_name} | GT [Tx Ty Tz Rx Ry Rz]\n{gt.tolist()}",
        fontsize=11
    )
    plt.tight_layout()
    plt.show()



