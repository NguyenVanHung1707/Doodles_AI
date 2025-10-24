import torch.nn as nn
import torch
from torchvision import transforms, datasets
import matplotlib.pyplot as plt
import gc

# ==========================
# DATA AUGMENTATION
# ==========================
big_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(degrees=(0, 55), translate=(0.2, 0.2), scale=(0.65, 1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

little_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_data_dir = r'E:\hung\monhoc\AI\prj\train ai\quickdraw_dataset\quickdraw_dataset\train'
valid_data_dir = r'E:\hung\monhoc\AI\prj\train ai\quickdraw_dataset\quickdraw_dataset\val'
test_data_dir = r'E:\hung\monhoc\AI\prj\train ai\quickdraw_dataset\quickdraw_dataset\test'

train_data = datasets.ImageFolder(train_data_dir,transform=big_transform)
valid_data = datasets.ImageFolder(valid_data_dir,transform=little_transform)
test_data = datasets.ImageFolder(test_data_dir,transform=little_transform)

train_loader = torch.utils.data.DataLoader(train_data, batch_size=256, shuffle=True)
valid_loader = torch.utils.data.DataLoader(valid_data, batch_size=400, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=400, shuffle=False)

number_of_classes = 10
train_size = number_of_classes * 2100
valid_size = number_of_classes * 600
test_size = number_of_classes * 300

# ===========================
# VGG16 MODEL
# ===========================
class VGG16(nn.Module):
    def __init__(self, num_classes=1000):
        super(VGG16, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096), nn.ReLU(True), nn.Dropout(),
            nn.Linear(4096, 4096), nn.ReLU(True), nn.Dropout(),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# ===========================
# TRAINING SETUP
# ===========================
device = torch.device('cuda:0')  # Kiểm tra có GPU không

model = VGG16(num_classes=number_of_classes)  # Khởi tạo model
model = model.to(device)
num_epochs = 70
learning_rate = 0.006
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.001, momentum=0.9)

graph = []
prev_train_loss = None

for epoch in range(num_epochs):
    total_train_loss = 0
    total_valid_loss = 0

    for i, data in enumerate(train_loader):
        images, labels = data
        optimizer.zero_grad()

        outputs = model(images.to(device))
        loss = criterion(outputs, labels.to(device))
        total_train_loss += loss.item() * images.size(0)
        loss.backward()
        optimizer.step()

        del images, labels, outputs
        torch.cuda.empty_cache()
        gc.collect()

    print('Epoch [{}/{}], Loss: {:.4f}'.format(epoch+1, num_epochs, total_train_loss/train_size))

    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in valid_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            total_valid_loss += criterion(outputs, labels).item() * labels.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            del images, labels, outputs

        print('Accuracy on {} validation images: {:.2f} %'.format(valid_size, 100 * correct / total))

    total_train_loss = total_train_loss / train_size
    total_valid_loss = total_valid_loss / valid_size
    graph.append((total_train_loss, total_valid_loss))

    if prev_train_loss is not None:
        diff = total_train_loss - prev_train_loss
        print('Diff: ', diff)

        if abs(diff) <= 0.0005:
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict()}, f'checkpoint{epoch+1}.pt')
            print("##############################")
            print("Stopped because of convergence")
            break
        elif abs(diff) >= 2:
            print("#############################")
            print("Stopped because of divergence")
            break

        prev_train_loss = total_train_loss
    else:
        prev_train_loss = total_train_loss

# SAVE FINAL MODEL
torch.save(model.state_dict(), 'model_vgg16.pth')

# PLOT LOSS
train_losses, valid_losses = zip(*graph)
plt.plot(train_losses, label='Training Loss')
plt.plot(valid_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training & Validation Loss')
plt.legend()
plt.show()

# TEST ACCURACY
total = 0
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        del images, labels, outputs

print('Accuracy on {} test images: {:.2f} %'.format(test_size, 100 * correct / total))
