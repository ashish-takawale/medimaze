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

import timm

device = 'cuda:0'

train_df = pd.read_csv('train_ggo3.csv')
# val_df = train_df[8000:]
# train_df = train_df[:8000]
val_df = train_df[5955:]
train_df = train_df[:5955]
# val_df = pd.read_csv('val.csv')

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
        return img, label#_cardiomegaly
    
# model = Model().to(device)


# model.load_state_dict(torch.load('pretrained_ggo.pth', map_location=device), strict=False)

# model_names = ['vitb_p32', 'resnet152', 'densenet121', 'efficientnetv2_m']
model_names = ['resnet152', 'densenet121']
models = [
    # timm.models.vit_base_patch16_224(num_classes=1),
    # timm.models.resnet152(num_classes=1),
    # timm.models.densenet121(num_classes=1),
    ModelResnet152(),
    ModelDensnet121(),
    # timm.models.efficientnetv2_m(num_classes=1),
]

# models = [
#     Model(),
# ]
print("Training GGO...")
for mi in range(len(model_names)):
    print("Model: ", model_names[mi])
    
    # if mi == 0:
    #     continue
    
    # if mi == 0:
    #     transform = transforms.Compose([
    #     transforms.Resize((224, 224)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406],
    #                         std=[0.229, 0.224, 0.225])])
        
    # else: 
    #     transform = transforms.Compose([
    #     transforms.Resize((512, 512)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406],
    #                         std=[0.229, 0.224, 0.225])])

    transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])])
        
    train_dataset = Dataset(train_df, transform=transform)
    val_dataset = Dataset(val_df, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, num_workers=32, pin_memory=True, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=16, num_workers=32, pin_memory=True, shuffle=False)
    
    model = models[mi].to('cuda:0')
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    crit = nn.BCEWithLogitsLoss()
    
    # EPOCHS = 5

    # train_loss = 10.0

    EPOCHS = 20

    train_loss = 10.0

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
        # print(y_preds.shape, y_true.shape)
        val_loss = crit(torch.tensor(y_preds), torch.tensor(y_true).float())
        acc = ((y_preds > 0).astype('uint8') == y_true).mean(0)
        auc = metrics.roc_auc_score(y_true, y_preds, average=None)
        recall = metrics.recall_score(y_true, (y_preds > 0).astype('uint8'), average=None)
        precision = metrics.precision_score(y_true, (y_preds > 0).astype('uint8'), average=None)
        f1 = metrics.f1_score(y_true, (y_preds > 0).astype('uint8'), average=None)

        # print(y_true.shape, y_preds.shape)
        print(f'Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}', flush=True)
        for j in range(len(label_names)):
            print(f'{label_names[j]}: Acc: {acc[j]:.4f} | AUC: {auc:.4f} | Recall: {recall[j]:.4f} | Precision: {precision[j]:.4f} | F1: {f1[j]:.4f}', flush=True)
        torch.save(model.state_dict(), f'models_ggo3/{model_names[mi]}_{epoch+1}.pth')


    test_df = pd.read_csv('val_ggo3.csv')
    test_dataset = Dataset(test_df, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=16, num_workers=12, pin_memory=True, shuffle=False)

    model.eval()
    y_preds = []
    y_true = []
    for i, (x, y) in enumerate(test_loader):
        x = x.to(device)
        y = y.to(device)
        with torch.no_grad():
            pred = model(x)
        y_preds.append(pred.detach().cpu().numpy())
        y_true.append(y.detach().cpu().numpy())

    y_preds = np.concatenate(y_preds)
    y_true = np.concatenate(y_true)
    # print(y_preds.shape, y_true.shape)
    val_loss = crit(torch.tensor(y_preds), torch.tensor(y_true).float())
    acc = ((y_preds > 0).astype('uint8') == y_true).mean(0)
    auc = metrics.roc_auc_score(y_true, y_preds, average=None)
    recall = metrics.recall_score(y_true, (y_preds > 0).astype('uint8'), average=None)
    precision = metrics.precision_score(y_true, (y_preds > 0).squeeze().astype('uint8'), average=None)
    f1 = metrics.f1_score(y_true, (y_preds > 0).astype('uint8'), average=None)

    # print(y_true.shape, y_preds.shape)
    print(f'Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}', flush=True)
    for j in range(len(label_names)):
        print(f'{label_names[j]}: Acc: {acc[j]:.4f} | AUC: {auc:.4f} | Recall: {recall[j]:.4f} | Precision: {precision[j]:.4f} | F1: {f1[j]:.4f}', flush=True)