import torch
import torchvision
from torch import nn
import torch.optim as optim
import torchvision.transforms as transforms

import matplotlib.pyplot as plt
from tqdm import tqdm

mean = (0.4914, 0.4822, 0.4465)
std  = (0.2023, 0.1994, 0.2010)

training_data_transformations = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ]
)

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=training_data_transformations)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN()
net = model.to(device)
criterion = nn.CrossEntropyLoss()   
optimizer = optim.Adam(net.parameters(), lr=0.001)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=40
)

best_accuracy = 0

for epoch in range(40):
    net.train()
    running_loss = 0.0
    for idx, (inputs, labels) in tqdm(enumerate(trainloader), total=len(trainloader)):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    scheduler.step() 
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for (images, label) in testloader:

            images = images.to(device)
            label = label.to(device)

            outputs = net(images)

            predicted = outputs.argmax(1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

    accuracy = 100 * correct / total
    if accuracy > best_accuracy : 
        best_accuracy = accuracy
        torch.save(net, "image_model.pth")

    print(f"Epoch {epoch + 1}, Loss: {running_loss / len(trainloader)} accurency: {accuracy}")

print("Training Finished")

net.eval()
correct = 0
total = 0
with torch.no_grad():
    for (images, label) in testloader:

        images = images.to(device)
        label = label.to(device)

        outputs = net(images)

        predicted = outputs.argmax(1)
        total += label.size(0)
        correct += (predicted == label).sum().item()

accuracy = 100 * correct / total
print(f"Test Accuracy: {accuracy}%")


images , labels = next(iter(testloader))
net.eval()
with torch.no_grad():
   pred = net(images.to(device))
   pred = pred.argmax(1)
   