import time
from dataset import ImageFolderDataset
from framework.tensor import Tensor
from framework.model import SimpleCNN
from framework.loss import CrossEntropyLoss
from framework.optim import SGD
# from framework.metrics import compute_model_metrics


# ==========================
# SETTINGS
# ==========================
DATA_PATH = "Assignment 1 Datasets/data_2"   # change to data_2 when needed
BATCH_SIZE = 8
EPOCHS = 1
LR = 0.01
# ==========================


print("Loading dataset...")
dataset = ImageFolderDataset(DATA_PATH)

num_classes = len(dataset.class_to_idx)
print("Detected number of classes:", num_classes)

model = SimpleCNN(num_classes=num_classes)
criterion = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=LR)

# --------- Print Efficiency Metrics ----------
# metrics = compute_model_metrics(
#     model,
#     input_shape=(3, 32, 32),
#     num_classes=num_classes
# )

# print("\n=== Model Efficiency Metrics ===")
# print("Total Parameters:", metrics["Parameters"])
# print("MACs per image:", metrics["MACs_per_image"])
# print("FLOPs per image:", metrics["FLOPs_per_image"])
# print("================================\n")


print("Starting training...\n")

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

        # ----- Accuracy -----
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
    print(f"Average Loss: {avg_loss:.6f}")
    print(f"Training Accuracy: {accuracy:.2f}%")
    print(f"Epoch Time: {epoch_time:.2f} seconds")
    print("==============================\n")

print("Training completed.")
