import cv2 
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

lines = open('nohup_train.out', 'r').read().split('\n')

# save in a pdf

labels = [ 'Consolidation', 'GGO', 'Nodule', 'Effusion', 'Fibrosis', 'Hilar', 'Pneumothorax' ]
line_num = 0

images = []

for lab_ind, label in enumerate(labels):
    label_lines = [ line for line in lines if label.lower() in line ]
    # print(label_lines)
    model_names = ['resnet152', 'densenet121', 'efficientnetv2_m']
    metrics_for_label = {}
    x = 0
    for i in range(len(model_names)):
        metrics_for_label[model_names[i]] = {
            'f1': [],
            'auc': []
        }
        for j in range(5):
            line = label_lines[x]
            auc = eval(line[line.find('AUC: ') + 5: line.find('AUC: ') + 11])
            f1 = eval(line[line.find('F1: ') + 4: line.find('F1: ') + 10])
            metrics_for_label[model_names[i]]['auc'].append(auc)
            metrics_for_label[model_names[i]]['f1'].append(f1)
            x += 1
        x += 1

    for model in model_names:
        plt.plot(range(5), metrics_for_label[model]['f1'])
    plt.legend(model_names)
    plt.xlabel('Epoch')
    plt.ylabel('F1')
    plt.title(f'{label} F1')

    # conver to numpy array
    plt.savefig('temp.png')
    plt.clf()

    img = Image.open('temp.png')
    img.save(f'temps/{label}_f1.png')
    images.append(f'temps/{label}_f1.png')
    
    for model in model_names:
        plt.plot(range(5), metrics_for_label[model]['auc'])
    plt.legend(model_names)
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.title(f'{label} AUC')

    # we need to save the plots in a pdf

    plt.savefig('temp.png')
    plt.clf()
    img = Image.open('temp.png')
    img.save(f'temps/{label}_auc.png')
    images.append(f'temps/{label}_auc.png')

# now we need to save the images in a pdf
c = canvas.Canvas('metrics.pdf', pagesize=letter)
for image in images:
    c.drawImage(image, 0, 0, width=600, height=400)
    c.showPage()
    
c.save()