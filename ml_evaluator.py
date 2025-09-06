import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torchvision import datasets, transforms

transform = transforms.ToTensor()

train_data = datasets.FashionMNIST(root="data", train=True, transform=transform, download=True)
test_data= datasets.FashionMNIST(root="data", train=False, transform=transform, download=True)

train_loader = DataLoader(train_data, batch_size=64, shuffle= True, num_workers=0, pin_memory=True)
test_loader= DataLoader(test_data, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

X_batch, y_batch = next(iter(train_loader))
#print(y_batch.tolist())
#print(X_batch.shape)

model = nn.Sequential(
    nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),
    nn.Conv2d(in_channels=32, out_channels=64,kernel_size=3, padding=1, stride=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),
    nn.Flatten(),
    nn.Linear(3136, 10)
)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr= 0.001)

epochs =5
device = torch.device("cuda")
model = model.to(device)

for epoch in range(1, epochs+1):
    model.train()
    running_loss = 0

    for X, y in train_loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()
        running_loss+= loss.item()

    avg_loss = running_loss/len(train_loader)
    print(f"Epoch {epoch} | Train Loss: {avg_loss:.4f}")

    model.eval()
    correct, total = 0,0
    with torch.no_grad():
        for X, y in test_loader:
            X=X.to(device, non_blocking=True)
            y=y.to(device,non_blocking=True)
            logits=model(X)
            preds = logits.argmax(dim=1)
            correct += (preds==y).sum().item()
            total += y.size(0)

    acc = 100.0 * correct / total
    print(f"Test accuracy: {acc:.2f}%")







X_batch = X_batch.to(device)
out = model(X_batch)
#print(out.shape)

