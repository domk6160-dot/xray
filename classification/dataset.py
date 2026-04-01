import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# === Dataset Balancing with Undersampling ===
def balance_dataset(cls_metadata_df, target_count=700, save_csv="balanced_metadata.csv"):
    print("Label distribution before balancing:")
    print(cls_metadata_df['label'].value_counts())

    normal_samples = cls_metadata_df[cls_metadata_df['label'] == 0].sample(
        n=target_count, random_state=42
    )
    tb_samples = cls_metadata_df[cls_metadata_df['label'] == 1]

    cls_metadata_balanced = pd.concat([normal_samples, tb_samples]).reset_index(drop=True)

    print("\nLabel distribution after balancing:")
    print(cls_metadata_balanced['label'].value_counts())
    print(f"Total samples after balancing: {len(cls_metadata_balanced)}")

    cls_metadata_balanced.to_csv(save_csv, index=False)
    return cls_metadata_balanced


# === Image Reading and Normalization ===
def load_and_preprocess_images(metadata, normal_dir, tb_dir, img_size=(224, 224)):
    cleaned_images, labels = [], []

    for fname, label in tqdm(zip(metadata['FILE NAME'], metadata['label']), desc="Processing images"):
        file_path = os.path.join(normal_dir, f"{fname}.png") if label == 0 else os.path.join(tb_dir, f"{fname}.png")
        if os.path.exists(file_path):
            img = cv2.imread(file_path)
            if img is not None:
                img = cv2.resize(img, img_size)
                img = img.astype(np.float32) / 255.0
                cleaned_images.append(img)
                labels.append(label)

    return np.array(cleaned_images), np.array(labels)


# === Train/Val/Test Split ===
def split_dataset(images, labels, test_size=0.2, val_size=0.5, random_state=42):
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# === Data Augmentation ===
def get_datagen():
    return ImageDataGenerator(
        rotation_range=5,
        width_shift_range=0.02,
        height_shift_range=0.02,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False,
        fill_mode='nearest'
    )
