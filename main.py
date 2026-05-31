import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


def load_datasets(batch_size=64):
    mnist_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    cifar_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    mnist_train = datasets.MNIST('./data', train=True, download=True, transform=mnist_transform)
    mnist_test = datasets.MNIST('./data', train=False, download=True, transform=mnist_transform)

    mnist_train_size = int(0.9 * len(mnist_train))
    mnist_val_size = len(mnist_train) - mnist_train_size
    mnist_train, mnist_val = random_split(mnist_train, [mnist_train_size, mnist_val_size])

    cifar_train = datasets.CIFAR10('./data', train=True, download=True, transform=cifar_transform)
    cifar_test = datasets.CIFAR10('./data', train=False, download=True, transform=cifar_transform)

    cifar_train_size = int(0.9 * len(cifar_train))
    cifar_val_size = len(cifar_train) - cifar_train_size
    cifar_train, cifar_val = random_split(cifar_train, [cifar_train_size, cifar_val_size])

    mnist_train_loader = DataLoader(mnist_train, batch_size=batch_size, shuffle=True, num_workers=2)
    mnist_val_loader = DataLoader(mnist_val, batch_size=batch_size, shuffle=False, num_workers=2)
    mnist_test_loader = DataLoader(mnist_test, batch_size=batch_size, shuffle=False, num_workers=2)

    cifar_train_loader = DataLoader(cifar_train, batch_size=batch_size, shuffle=True, num_workers=2)
    cifar_val_loader = DataLoader(cifar_val, batch_size=batch_size, shuffle=False, num_workers=2)
    cifar_test_loader = DataLoader(cifar_test, batch_size=batch_size, shuffle=False, num_workers=2)


    return {
        'mnist': {
            'train': mnist_train_loader,
            'val': mnist_val_loader,
            'test': mnist_test_loader
        },
        'cifar': {
            'train': cifar_train_loader,
            'val': cifar_val_loader,
            'test': cifar_test_loader
        }
    }


class SimpleCNN(nn.Module):

    def __init__(self, num_classes=10, in_channels=1):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(128, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class AdvancedCNN(nn.Module):

    def __init__(self, num_classes=10, in_channels=1):
        super(AdvancedCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)

        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)

        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(256, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)

        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.global_pool(x)

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x

def train_epoch(model, device, train_loader, optimizer, criterion, epoch):
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        pbar.set_postfix({'Loss': loss.item(), 'Acc': 100. * correct / total})

    train_loss /= len(train_loader)
    train_acc = 100. * correct / total

    return train_loss, train_acc


def evaluate(model, device, data_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()

            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    test_loss /= len(data_loader)
    test_acc = 100. * correct / total

    return test_loss, test_acc, all_preds, all_targets


def train_model(model, train_loader, val_loader, test_loader, model_name,
                learning_rate=0.001, num_epochs=10):

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5
    )

    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    best_val_acc = 0

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_epoch(model, device, train_loader,
                                            optimizer, criterion, epoch)

        val_loss, val_acc, _, _ = evaluate(model, device, val_loader, criterion)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'best_{model_name}.pth')

        old_lr = optimizer.param_groups[0]['lr']

        scheduler.step(val_acc)

        new_lr = optimizer.param_groups[0]['lr']

        if new_lr < old_lr:
            pass
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

    training_time = time.time() - start_time

    model.load_state_dict(torch.load(f'best_{model_name}.pth'))
    test_loss, test_acc, test_preds, test_targets = evaluate(model, device, test_loader, criterion)


    f1 = f1_score(test_targets, test_preds, average='weighted')

    results = {
        'model_name': model_name,
        'train_losses': train_losses,
        'train_accs': train_accs,
        'val_losses': val_losses,
        'val_accs': val_accs,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'test_preds': test_preds,
        'test_targets': test_targets,
        'training_time': training_time,
        'f1_score': f1
    }

    return model, results


def parameter_experiment(data_loaders, model_class, in_channels=1):

    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    batch_sizes = [32, 64, 128]

    results_df = pd.DataFrame(columns=['Learning Rate', 'Batch Size',
                                       'Training Time', 'Test Accuracy'])

    for lr in learning_rates:
        for batch_size in batch_sizes:

            data_loaders_exp = load_datasets(batch_size=batch_size)

            model = model_class(in_channels=in_channels).to(device)

            start_time = time.time()
            model = train_simple_model(model, data_loaders_exp['mnist']['train'],
                                       data_loaders_exp['mnist']['test'], lr=lr, epochs=5)
            training_time = time.time() - start_time

            test_loss, test_acc, _, _ = evaluate(model, device,
                                                 data_loaders_exp['mnist']['test'],
                                                 nn.CrossEntropyLoss())

            new_row = pd.DataFrame({
                'Learning Rate': [lr],
                'Batch Size': [batch_size],
                'Training Time': [training_time],
                'Test Accuracy': [test_acc]
            })
            results_df = pd.concat([results_df, new_row], ignore_index=True)

    return results_df


def train_simple_model(model, train_loader, test_loader, lr=0.001, epochs=5):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    return model


def plot_training_history(results, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(results['train_losses'], label='Train Loss', linewidth=2)
    axes[0].plot(results['val_losses'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{model_name} - Loss Curve')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(results['train_accs'], label='Train Accuracy', linewidth=2)
    axes[1].plot(results['val_accs'], label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title(f'{model_name} - Accuracy Curve')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{model_name}_training_history.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(predictions, targets, dataset_name, class_names):
    cm = confusion_matrix(targets, predictions)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {dataset_name}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{dataset_name}.png', dpi=150, bbox_inches='tight')
    plt.show()



def visualize_predictions(model, data_loader, device, dataset_name, num_samples=10):
    model.eval()

    correct_samples = []
    incorrect_samples = []

    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)

            for i in range(len(data)):
                if predicted[i] == target[i] and len(correct_samples) < num_samples:
                    correct_samples.append((data[i].cpu(), target[i].cpu(), predicted[i].cpu()))
                elif predicted[i] != target[i] and len(incorrect_samples) < num_samples:
                    incorrect_samples.append((data[i].cpu(), target[i].cpu(), predicted[i].cpu()))

                if len(correct_samples) >= num_samples and len(incorrect_samples) >= num_samples:
                    break
            if len(correct_samples) >= num_samples and len(incorrect_samples) >= num_samples:
                break

    fig, axes = plt.subplots(2, num_samples, figsize=(15, 4))

    for i in range(num_samples):
        img, true_label, pred_label = correct_samples[i]
        img = img.numpy().transpose(1, 2, 0)

        if dataset_name == 'MNIST':
            img = img * 0.3081 + 0.1307
            img = np.clip(img, 0, 1)
            axes[0, i].imshow(img[:, :, 0], cmap='gray')
        else:
            img = img * [0.2470, 0.2435, 0.2616] + [0.4914, 0.4822, 0.4465]
            img = np.clip(img, 0, 1)
            axes[0, i].imshow(img)

        axes[0, i].set_title(f'True/Pred: {true_label}/{pred_label}')
        axes[0, i].axis('off')

    axes[0, 0].set_ylabel('Correct Predictions', fontsize=12)

    for i in range(num_samples):
        img, true_label, pred_label = incorrect_samples[i]
        img = img.numpy().transpose(1, 2, 0)

        if dataset_name == 'MNIST':
            img = img * 0.3081 + 0.1307
            img = np.clip(img, 0, 1)
            axes[1, i].imshow(img[:, :, 0], cmap='gray')
        else:
            img = img * [0.2470, 0.2435, 0.2616] + [0.4914, 0.4822, 0.4465]
            img = np.clip(img, 0, 1)
            axes[1, i].imshow(img)

        axes[1, i].set_title(f'True: {true_label}\nPred: {pred_label}')
        axes[1, i].axis('off')

    axes[1, 0].set_ylabel('Incorrect Predictions', fontsize=12)

    plt.suptitle(f'{dataset_name} - Sample Predictions', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{dataset_name}_predictions_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_comparison(results_list, metric_name, title):
    model_names = [r['model_name'] for r in results_list]
    metric_values = [r[metric_name] for r in results_list]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, metric_values)
    plt.xlabel('Model')
    plt.ylabel(metric_name)
    plt.title(title)

    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{value:.2f}' if isinstance(value, float) else f'{value:.0f}',
                 ha='center', va='bottom')

    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{metric_name}_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()


def main():
    data_loaders = load_datasets(batch_size=64)

    print("SimpleCNN on MNIST")
    mnist_model1 = SimpleCNN(in_channels=1)
    mnist_model1, mnist_results1 = train_model(
        mnist_model1,
        data_loaders['mnist']['train'],
        data_loaders['mnist']['val'],
        data_loaders['mnist']['test'],
        model_name="SimpleCNN_MNIST",
        learning_rate=0.001,
        num_epochs=10
    )

    print("\nSimpleCNN on CIFAR-10")
    cifar_model1 = SimpleCNN(in_channels=3)
    cifar_model1, cifar_results1 = train_model(
        cifar_model1,
        data_loaders['cifar']['train'],
        data_loaders['cifar']['val'],
        data_loaders['cifar']['test'],
        model_name="SimpleCNN_CIFAR10",
        learning_rate=0.001,
        num_epochs=15
    )

    print("\nAdvancedCNN on MNIST")
    mnist_model2 = AdvancedCNN(in_channels=1)
    mnist_model2, mnist_results2 = train_model(
        mnist_model2,
        data_loaders['mnist']['train'],
        data_loaders['mnist']['val'],
        data_loaders['mnist']['test'],
        model_name="AdvancedCNN_MNIST",
        learning_rate=0.001,
        num_epochs=10
    )

    print("\nParameter Exploration on MNIST")
    param_results = parameter_experiment(data_loaders, SimpleCNN, in_channels=1)
    print(param_results.to_string(index=False))

    print("\nAdvancedCNN on CIFAR-10")
    cifar_model2 = AdvancedCNN(in_channels=3)
    cifar_model2, cifar_results2 = train_model(
        cifar_model2,
        data_loaders['cifar']['train'],
        data_loaders['cifar']['val'],
        data_loaders['cifar']['test'],
        model_name="AdvancedCNN_CIFAR10",
        learning_rate=0.001,
        num_epochs=15
    )

    plot_training_history(mnist_results1, "SimpleCNN_MNIST")
    plot_training_history(cifar_results1, "SimpleCNN_CIFAR10")
    plot_training_history(mnist_results2, "AdvancedCNN_MNIST")
    plot_training_history(cifar_results2, "AdvancedCNN_CIFAR10")

    mnist_classes = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    plot_confusion_matrix(mnist_results1['test_preds'], mnist_results1['test_targets'],
                          "MNIST_SimpleCNN", mnist_classes)
    plot_confusion_matrix(mnist_results2['test_preds'], mnist_results2['test_targets'],
                          "MNIST_AdvancedCNN", mnist_classes)

    cifar_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                     'dog', 'frog', 'horse', 'ship', 'truck']
    plot_confusion_matrix(cifar_results1['test_preds'], cifar_results1['test_targets'],
                          "CIFAR10_SimpleCNN", cifar_classes)
    plot_confusion_matrix(cifar_results2['test_preds'], cifar_results2['test_targets'],
                          "CIFAR10_AdvancedCNN", cifar_classes)

    visualize_predictions(mnist_model1, data_loaders['mnist']['test'],
                          device, "MNIST", num_samples=5)
    visualize_predictions(cifar_model1, data_loaders['cifar']['test'],
                          device, "CIFAR-10", num_samples=5)

    all_results = [mnist_results1, cifar_results1, mnist_results2, cifar_results2]
    plot_comparison(all_results, 'test_acc', 'Test Accuracy Comparison')
    plot_comparison(all_results, 'training_time', 'Training Time Comparison (seconds)')
    plot_comparison(all_results, 'f1_score', 'F1 Score Comparison')

    comparison_data = {
        'Dataset': ['MNIST', 'MNIST', 'CIFAR-10', 'CIFAR-10'],
        'Model': ['SimpleCNN', 'AdvancedCNN', 'SimpleCNN', 'AdvancedCNN'],
        'Accuracy': [mnist_results1['test_acc'], mnist_results2['test_acc'],
                     cifar_results1['test_acc'], cifar_results2['test_acc']],
        'Training Time': [mnist_results1['training_time'], mnist_results2['training_time'],
                          cifar_results1['training_time'], cifar_results2['training_time']],
        'F1 Score': [mnist_results1['f1_score'], mnist_results2['f1_score'],
                     cifar_results1['f1_score'], cifar_results2['f1_score']]
    }

    df_comparison = pd.DataFrame(comparison_data)
    print(df_comparison.to_string(index=False))

    if not param_results.empty:
        plt.figure(figsize=(10, 6))
        for bs in param_results['Batch Size'].unique():
            subset = param_results[param_results['Batch Size'] == bs]
            plt.plot(subset['Learning Rate'], subset['Test Accuracy'],
                     marker='o', label=f'Batch Size={bs}', linewidth=2)

        plt.xscale('log')
        plt.xlabel('Learning Rate (log scale)')
        plt.ylabel('Test Accuracy (%)')
        plt.title('Effect of Learning Rate and Batch Size on Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('parameter_effect_accuracy.png', dpi=150, bbox_inches='tight')
        plt.show()

        plt.figure(figsize=(10, 6))
        for lr in param_results['Learning Rate'].unique():
            subset = param_results[param_results['Learning Rate'] == lr]
            plt.plot(subset['Batch Size'], subset['Training Time'],
                     marker='s', label=f'LR={lr}', linewidth=2)

        plt.xlabel('Batch Size')
        plt.ylabel('Training Time (seconds)')
        plt.title('Effect of Batch Size on Training Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('parameter_effect_time.png', dpi=150, bbox_inches='tight')
        plt.show()

    df_comparison.to_csv('model_comparison.csv', index=False)
    if not param_results.empty:
        param_results.to_csv('parameter_experiment_results.csv', index=False)
