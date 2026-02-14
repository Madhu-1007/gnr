import time
from dataset import ImageFolderDataset
from framework.tensor import Tensor
from framework.model import SimpleCNN
from framework.loss import CrossEntropyLoss
from framework.optim import SGD


# ==========================
# SETTINGS
# ==========================
DATA_PATH = "Assignment 1 Datasets/data_1"
BATCH_SIZE = 8
EPOCHS = 10   # start with 1 epoch to measure time
LR = 0.01
# ==========================


print("Loading dataset...")
dataset = ImageFolderDataset(DATA_PATH)

model = SimpleCNN(num_classes=10)
criterion = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=LR)

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    start_epoch = time.time()
    total_loss = 0.0
    correct = 0
    total = 0

    num_batches = len(dataset) // BATCH_SIZE

    for batch_idx in range(num_batches):

        batch_images, batch_labels = dataset.get_batch(BATCH_SIZE, batch_idx)

        x = Tensor(batch_images, requires_grad=False)

        logits = model(x)
        loss = criterion(logits, batch_labels)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.data

        # ---- Accuracy Calculation ----
        for b in range(len(logits.data)):
            pred_class = logits.data[b].index(max(logits.data[b]))
            if pred_class == batch_labels[b]:
                correct += 1
            total += 1

        if batch_idx % 500 == 0:
            print(f"Batch {batch_idx}/{num_batches}")

    epoch_time = time.time() - start_epoch

    avg_loss = total_loss / num_batches
    accuracy = 100.0 * correct / total

    print("\n==============================")
    print(f"Epoch {epoch}")
    print(f"Average Loss: {avg_loss}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Epoch Time: {epoch_time:.2f} seconds")
    print("==============================\n")
