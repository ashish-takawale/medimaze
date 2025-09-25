import pandas as pd
import os
import sklearn.utils as utils
import multiprocessing
import pydicom
import numpy as np
import cv2

os.makedirs('ggo3_pngs', exist_ok=True)

normal = os.listdir('normal')
ggo2 = os.listdir('ggo2')

dicoms_ggo2 = []

for patient in normal:
    p = [ f"normal/{patient}/{i}" for i in os.listdir(f"normal/{patient}") if os.path.isdir(f"normal/{patient}/{i}") ]
    for i in p:
        t = os.listdir(i)
        if len(t) > 0:
            dicom_path = i + "/" + t[0]
            dicoms_ggo2.append([patient, dicom_path, 0])   

print(len(dicoms_ggo2))

for patient in ggo2:
    p = [ f"ggo2/{patient}/{i}" for i in os.listdir(f"ggo2/{patient}") if os.path.isdir(f"ggo2/{patient}/{i}") ]
    for i in p:
        t = os.listdir(i)
        if len(t) > 0:
            dicom_path = i + "/" + t[0]
            dicoms_ggo2.append([patient, dicom_path, 1])

print(len(dicoms_ggo2))
    
dicoms_ggo2 = pd.DataFrame(dicoms_ggo2, columns=['patient', 'dicom_path', 'ggo2'])

print(dicoms_ggo2.shape)

def dicom2png(path):
    try:
        dcm = pydicom.dcmread(path)
        # print('read dicom', time.time() - s)
        arr = dcm.pixel_array.astype(np.float32)
        rescale_intercept = dcm.RescaleIntercept if 'RescaleIntercept' in dcm else 0.0
        rescale_slope = dcm.RescaleSlope if 'RescaleSlope' in dcm else 1.0
        # check multi value
        ww = dcm.WindowWidth if 'WindowWidth' in dcm else (arr.max() - arr.min())
        wc = dcm.WindowCenter if 'WindowCenter' in dcm else (arr.max() + arr.min()) / 2.0
        # check multi value

            
        min_value = wc - ww // 2
        max_value = wc + ww // 2

#         if 'PhotometricInterpretation' in dcm and dcm.PhotometricInterpretation == 'MONOCHROME1':
#             arr = max_value - arr
        arr = np.clip(arr, min_value, max_value)
        arr = (((arr - min_value) / (max_value - min_value)) * 255).astype(np.uint8)

        arr = arr[..., None]
        arr = np.concatenate([arr, arr, arr], axis=-1)
        arr = cv2.resize(arr, (512, 512))
        # arr = arr.transpose(2, 0, 1)

        cv2.imwrite('ggo3_pngs/' + path.replace('.dic', '.png').replace('/', '_'), arr)
        
    except Exception as e:
        print("Error: ", e, path)

        
paths = dicoms_ggo2.dicom_path.tolist()

pool = multiprocessing.Pool(24)
pool.map(dicom2png, paths)
            
dicoms_ggo2['png_path'] = dicoms_ggo2.dicom_path.map(lambda x: 'ggo3_pngs/' + x.replace('/', '_').replace('dic', 'png'))

dicoms_ggo2 = utils.shuffle(dicoms_ggo2, random_state=42)
dicoms_ggo2 = dicoms_ggo2.reset_index(drop=True)

patients = dicoms_ggo2.patient.unique().tolist()

train_patients = patients[:int(0.8 * len(patients))]
val_patients = patients[int(0.8 * len(patients)):]

dicoms_train = dicoms_ggo2[dicoms_ggo2.patient.isin(train_patients)]
dicoms_val = dicoms_ggo2[dicoms_ggo2.patient.isin(val_patients)]

print(dicoms_train.shape, dicoms_val.shape)

dicoms_train = dicoms_train.reset_index(drop=True)
dicoms_val = dicoms_val.reset_index(drop=True)

dicoms_train.to_csv('train_ggo3.csv', index=False)
dicoms_val.to_csv('val_ggo3.csv', index=False)