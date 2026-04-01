import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def preprocess_image(image_path, target_size=(224, 224)):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, target_size)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)
    return img

def preprocess_mask(mask_path, target_size=(224, 224)):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, target_size)
    mask = mask.astype("float32") / 255.0
    mask = np.expand_dims(mask, axis=-1)
    return mask

def split_dataset(images, masks, test_size=0.15, val_size=0.15):
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, masks, test_size=(test_size+val_size), random_state=42
    )
    val_ratio = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=42
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
