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

# train_df = pd.read_csv('train_swineflu2.csv')
# val_df = train_df[5000:]
# train_df = train_df[:5000]
# val_df = pd.read_csv('val.csv')

label_names = ['ggo']

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.model = tmodels.densenet121(pretrained=True)
        self.model.classifier = nn.Linear(1024, 1)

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
        label_swineflu = self.df.iloc[idx]['ggo']
        label = np.array([label_swineflu])
        if self.transform:
            img = self.transform(img)
        return img, label#_swineflu

# model_names = ['densenet121']
# models = [
#     # timm.models.vit_base_patch16_224(num_classes=1),
#     # timm.models.resnet152(num_classes=1),
#     timm.models.densenet121(num_classes=1),
#     # timm.models.efficientnetv2_m(num_classes=1),
# ]

# # models = [
# #     Model(),
# # ]
transform = transforms.Compose([
transforms.Resize((512, 512)),
transforms.ToTensor(),
transforms.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225])])
# val_dataset = Dataset(val_df, transform=transform)
# val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, num_workers=1, pin_memory=True, shuffle=False)

test_df = pd.read_csv('ggo_val6.csv')
test_dataset = Dataset(test_df, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, pin_memory=True, shuffle=False)
        
model = Model()
model.load_state_dict(torch.load("/data/xray_server_data/models/ggo_int5.pth"),strict=False)
model = model.eval()
model = model.to(device)
y_preds = []
y_true = []
for i, (x, y) in enumerate(test_loader):
    x = x.to(device)
    y = y.to(device)
    with torch.no_grad():
        pred = model(x)
    y_preds.append(pred.detach().cpu().numpy())
    y_true.append(y.detach().cpu().numpy())
    print(i, len(test_loader), end='\r', flush=True)

y_preds = np.concatenate(y_preds)
y_true = np.concatenate(y_true)
print(y_preds.shape, y_true.shape)

acc = ((y_preds > 0).astype('uint8') == y_true).mean(0)
auc = metrics.roc_auc_score(y_true, y_preds, average=None)
recall = metrics.recall_score(y_true, (y_preds > 0).astype('uint8'), average=None)
precision = metrics.precision_score(y_true, (y_preds > 0).squeeze().astype('uint8'), average=None)
f1 = metrics.f1_score(y_true, (y_preds > 0).astype('uint8'), average=None)

for j in range(len(label_names)):
    print(f'{label_names[j]}: Acc: {acc[j]:.4f} | AUC: {auc:.4f} | Recall: {recall[j]:.4f} | Precision: {precision[j]:.4f} | F1: {f1[j]:.4f}', flush=True)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# save predictions to csv
test_df['pred'] = sigmoid(y_preds)
test_df.to_csv('ggoval_hub/val6_pred_int5.csv', index=False)