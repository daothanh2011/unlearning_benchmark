import os
from PIL import Image
from torch.utils.data import Dataset

class CIFAR10Dataset(Dataset):
    """custom pytorch dataset to parse the split/class/image structure of cifar-10."""

    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        self.image_paths = []
        self.labels = []

        self.split_dir = os.path.join(root_dir, split)
        if not os.path.exists(self.split_dir):
            raise RuntimeError(f"split directory not found: {self.split_dir}")

        self.class_names = sorted([c for c in os.listdir(self.split_dir) if os.path.isdir(os.path.join(self.split_dir, c))])
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}

        for class_name in self.class_names:
            class_idx = self.class_to_idx[class_name]
            class_dir = os.path.join(self.split_dir, class_name)
            for img_name in sorted(os.listdir(class_dir)):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(class_dir, img_name))
                    self.labels.append(class_idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]
