import torch
import torch.nn as nn
import torchvision.models as tmodels
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
from PIL import Image
from sklearn import metrics

device = 'cuda:0'

# Define label names
label_names = ['ggo']

# Define Model
class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.model = tmodels.densenet121(pretrained=True)
        self.model.classifier = nn.Linear(1024, 1)

    def forward(self, x):
        x = self.model(x)
        return x

# Define Dataset
class Dataset(torch.utils.data.Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['png_path']
        img = Image.open(img_path).convert('RGB')
        label = self.df.iloc[idx]['ggo']
        label = np.array([label], dtype=np.float32)  # Ensure float32 for compatibility
        if self.transform:
            img = self.transform(img)
        return img, label

# Transformations
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Test Data
test_df = pd.read_csv('ggo_val6.csv')
test_dataset = Dataset(test_df, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, pin_memory=True, shuffle=False)

# Load Model
model = Model()
try:
    model.load_state_dict(torch.load('models_ggo4/densenet121_17.pth', map_location=device), strict=False)
except RuntimeError as e:
    print(f"Model loading error: {e}")
model = model.eval().to(device)

# Validation Loop
y_preds = []
y_true = []
for i, (x, y) in enumerate(test_loader):
    x = x.to(device)
    y = y.to(device)
    with torch.no_grad():
        pred = model(x)
    y_preds.append(pred.detach().cpu().numpy())
    y_true.append(y.detach().cpu().numpy())
    # print(f"Processing {i + 1}/{len(test_loader)}", end='\r', flush=True)

y_preds = np.concatenate(y_preds).squeeze()  # Flatten predictions
y_true = np.concatenate(y_true).squeeze()   # Flatten ground truth
# print(f"Predictions and true labels shapes: {y_preds.shape}, {y_true.shape}")

# Metrics Calculation
try:
    acc = ((y_preds > 0).astype('uint8') == y_true.astype('uint8')).mean()
    auc = metrics.roc_auc_score(y_true, y_preds)
    recall = metrics.recall_score(y_true, (y_preds > 0).astype('uint8'))
    precision = metrics.precision_score(y_true, (y_preds > 0).astype('uint8'))
    f1 = metrics.f1_score(y_true, (y_preds > 0).astype('uint8'))

    print(f"Accuracy: {acc:.4f} | AUC: {auc:.4f} | Recall: {recall:.4f} | Precision: {precision:.4f} | F1 Score: {f1:.4f}")
except ValueError as e:
    print(f"Metrics calculation error: {e}")

# Save Predictions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

test_df['pred'] = sigmoid(y_preds)
output_path = 'ggoval_hub/ggo6_preds_D17.csv'
test_df.to_csv(output_path, index=False)
print(f"Predictions saved to {output_path}")
