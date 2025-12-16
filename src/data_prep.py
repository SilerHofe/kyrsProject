import csv
import os

# Путь к файлу с разделением
partition_file = '../data/CelebAMask-HQ-mask-anno/list_eval_partition.csv'

# Чтение файла
train_list = []
test_list = []

with open(partition_file, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row['partition'] == '0':
            train_list.append(row['image_id'])
        elif row['partition'] == '2':
            test_list.append(row['image_id'])

# Сохранение списков
with open('../data/train.txt', 'w') as f:
    for img in train_list:
        f.write(img + '\n')

with open('../data/test.txt', 'w') as f:
    for img in test_list:
        f.write(img + '\n')

print(f"Train images: {len(train_list)}")
print(f"Test images: {len(test_list)}")