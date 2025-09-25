import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tmodels
import torchvision.transforms as transforms

import numpy as np
import os
import pandas as pd
import random
from PIL import Image

import sklearn.metrics as metrics
from sklearn.metrics import confusion_matrix, matthews_corrcoef, cohen_kappa_score
import matplotlib.pyplot as plt

import timm

device = 'cuda:0'

# Create a directory to save models and plots
output_dir = "models_ggo4"
os.makedirs(output_dir, exist_ok=True)

train_df = pd.read_csv('train_ggo3.csv')
val_df = train_df[5955:]
train_df = train_df[:5955]
label_names = ['ggo']

class ModelDensnet121(nn.Module):
    def __init__(self):
        super(ModelDensnet121, self).__init__()
        self.model = tmodels.densenet121(pretrained=True)
        self.model.classifier = nn.Linear(1024, 1)
    def forward(self, x):
        x = self.model(x)
        return x 

class ModelResnet152(nn.Module):
    def __init__(self):
        super(ModelResnet152, self).__init__()
        self.model = tmodels.resnet152(pretrained=True)
        self.model.fc = nn.Linear(2048, 1)
    def forward(self, x):
        x = self.model(x)
        return x

class Dataset(torch.utils.data.Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['png_path']
        img = Image.open(img_path).convert('RGB')
        label_ggo = self.df.iloc[idx]['ggo']
        label = np.array([label_ggo])
        if self.transform:
            img = self.transform(img)
        return img, label

model_names = ['densenet121']
models = [ModelResnet152(), ModelDensnet121()]

print("Training GGO...")
for mi in range(len(model_names)):
    print("Model: ", model_names[mi])

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])])

    train_dataset = Dataset(train_df, transform=transform)
    val_dataset = Dataset(val_df, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, num_workers=32, pin_memory=True, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=16, num_workers=32, pin_memory=True, shuffle=False)

    model = models[mi].to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    crit = nn.BCEWithLogitsLoss()

    EPOCHS = 50
    train_losses = []
    val_losses = []
    val_accuracies = []

    for epoch in range(EPOCHS):
        model.train()
        for i, (x, y) in enumerate(train_loader):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = crit(pred, y.float())
            loss.backward()
            optimizer.step()
            train_loss = loss.item()
            if i % 100 == 0:
                print(f'Epoch {epoch+1}/{EPOCHS} | Step {i+1}/{len(train_loader)} | Train Loss: {train_loss:.4f}', flush=True)
        train_losses.append(train_loss)

        model.eval()
        y_preds = []
        y_true = []
        for i, (x, y) in enumerate(val_loader):
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                pred = model(x)
            y_preds.append(pred.detach().cpu().numpy())
            y_true.append(y.detach().cpu().numpy())

        y_preds = np.concatenate(y_preds)
        y_true = np.concatenate(y_true)
        val_loss = crit(torch.tensor(y_preds), torch.tensor(y_true).float())
        acc = ((y_preds > 0).astype('uint8') == y_true).mean(0)
        auc = metrics.roc_auc_score(y_true, y_preds, average=None)
        recall = metrics.recall_score(y_true, (y_preds > 0).astype('uint8'), average=None)
        precision = metrics.precision_score(y_true, (y_preds > 0).astype('uint8'), average=None)
        f1 = metrics.f1_score(y_true, (y_preds > 0).astype('uint8'), average=None)

        # Additional Metrics
        cm = confusion_matrix(y_true, (y_preds > 0).astype('uint8'))
        specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
        mcc = matthews_corrcoef(y_true, (y_preds > 0).astype('uint8'))
        kappa = cohen_kappa_score(y_true, (y_preds > 0).astype('uint8'))

        val_losses.append(val_loss.item())
        val_accuracies.append(acc.mean())

        # Print metrics
        print(f'Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}', flush=True)

        # If metrics are arrays with one element, extract the scalar value
        acc = acc[0] if isinstance(acc, np.ndarray) else acc
        auc = auc[0] if isinstance(auc, np.ndarray) else auc
        recall = recall[0] if isinstance(recall, np.ndarray) else recall
        precision = precision[0] if isinstance(precision, np.ndarray) else precision
        f1 = f1[0] if isinstance(f1, np.ndarray) else f1

        # Print metrics for the single label (ggo)
        print(f'{label_names[0]}: Acc: {acc:.4f} | AUC: {auc:.4f} | Recall: {recall:.4f} | Precision: {precision:.4f} | F1: {f1:.4f}', flush=True)

        # Compute specificity (True Negative Rate)
        tn, fp, fn, tp = metrics.confusion_matrix(y_true, (y_preds > 0).astype('uint8')).ravel()
        specificity = tn / (tn + fp)

        # Compute MCC (Matthews Correlation Coefficient)
        mcc = metrics.matthews_corrcoef(y_true, (y_preds > 0).astype('uint8'))

        # Compute Cohen's Kappa
        kappa = metrics.cohen_kappa_score(y_true, (y_preds > 0).astype('uint8'))

        # Print additional metrics
        print(f"Specificity: {specificity:.4f} | MCC: {mcc:.4f} | Cohen's Kappa: {kappa:.4f}", flush=True)

        # Save metrics plot
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, epoch+2), val_accuracies, label="Validation Accuracy", color="green", marker="o")
        plt.plot(range(1, epoch+2), val_losses, label="Validation Loss", color="blue", marker="o")
        plt.xlabel("Epochs")
        plt.ylabel("Metrics")
        plt.title(f"Metrics for Model: {model_names[mi]}")
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plot_path = os.path.join(output_dir, f"{model_names[mi]}_metrics_epoch_{epoch+1}.png")
        plt.savefig(plot_path)
        plt.close()

        torch.save(model.state_dict(), f'{output_dir}/{model_names[mi]}_{epoch+1}.pth')
