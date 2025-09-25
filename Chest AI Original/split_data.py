import pandas as pd 
import os
import sklearn.utils as sku

ggo2 = os.listdir('ggo2_pngs/')
normal = os.listdir('normal_pngs/')

df = []
for i in ggo2:
    df.append(['ggo2_pngs/'+i, 1])

for i in normal:
    df.append(['normal_pngs/'+i, 0])

df = pd.DataFrame(df, columns=['png_path', 'ggo'])

df = sku.shuffle(df, random_state=42)

train = df[:int(len(df)*0.8)]
val = df[int(len(df)*0.8):]

train.to_csv('train_ggo2.csv', index=False)
val.to_csv('val_ggo2.csv', index=False)
