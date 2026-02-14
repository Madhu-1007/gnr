import os
import cv2
import time
from framework.tensor import Tensor


class ImageFolderDataset:
    def __init__(self, root_dir):

        start_time = time.time()

        self.images = []
        self.labels = []

        # Sorted class names → consistent label mapping
        class_names = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

        for cls in class_names:
            class_path = os.path.join(root_dir, cls)

            if not os.path.isdir(class_path):
                continue

            for file in os.listdir(class_path):
                if file.endswith(".png") or file.endswith(".jpg"):

                    img_path = os.path.join(class_path, file)

                    img = cv2.imread(img_path)

                    if img is None:
                        continue

                    img = cv2.resize(img, (32, 32))

                    # Convert BGR → RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    # Normalize to [0,1]
                    img = img / 255.0

                    # Convert to (C, H, W)
                    img_chw = [
                        [[float(img[i][j][c]) for j in range(32)] for i in range(32)]
                        for c in range(3)
                    ]

                    self.images.append(img_chw)
                    self.labels.append(self.class_to_idx[cls])

        self.loading_time = time.time() - start_time

        print(f"Dataset loaded in {self.loading_time:.2f} seconds")
        print(f"Total samples: {len(self.images)}")
        print(f"Classes: {self.class_to_idx}")

    def __len__(self):
        return len(self.images)

    def get_batch(self, batch_size, idx):

        batch_images = []
        batch_labels = []

        start = idx * batch_size
        end = min(start + batch_size, len(self.images))

        for i in range(start, end):
            batch_images.append(self.images[i])
            batch_labels.append(self.labels[i])

        return batch_images, batch_labels
