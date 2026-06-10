import os
import torchvision
from torchvision.datasets import CIFAR10

def download_cifar10(root_dir="./dataset/data_folder/cifar10"):
    """downloads CIFAR-10 and saves images into train/test/classname/image.png structure."""
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

    for split, is_train in [("train", True), ("test", False)]:
        dataset = CIFAR10(root="/tmp/cifar10_raw", train=is_train, download=True)
        for class_name in class_names:
            os.makedirs(os.path.join(root_dir, split, class_name), exist_ok=True)

        counters = {c: 0 for c in class_names}
        for img, label in zip(dataset.data, dataset.targets):
            class_name = class_names[label]
            img_pil = torchvision.transforms.ToPILImage()(
                __import__('torch').tensor(img).permute(2, 0, 1)
            )
            save_path = os.path.join(root_dir, split, class_name, f"{counters[class_name]:05d}.png")
            img_pil.save(save_path)
            counters[class_name] += 1

        print(f"[*] {split}: saved {sum(counters.values())} images to {root_dir}/{split}/")

if __name__ == "__main__":
    download_cifar10()
