import numpy as np
import cv2
import time
from sklearn.model_selection import KFold
from tensorflow.keras.callbacks import EarlyStopping
from .densenet_model import build_model

def train_kfold(X_train, y_train, datagen, n_splits=10, batch_size=8, epochs=50):
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results, fold_times, all_histories = [], [], []
    best_val_acc, best_fold = -1, -1
    total_start_time = time.time()

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train, y_train), 1):
        print(f'\nFold {fold}/{n_splits}')
        start_time = time.time()

        X_train_fold = np.array([cv2.resize(img, (224, 224)) for img in X_train[train_idx]])
        y_train_fold = y_train[train_idx]
        X_val_fold = np.array([cv2.resize(img, (224, 224)) for img in X_train[val_idx]])
        y_val_fold = y_train[val_idx]

        model = build_model()
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

        train_generator = datagen.flow(X_train_fold, y_train_fold, batch_size=batch_size)

        history = model.fit(
            train_generator,
            steps_per_epoch=len(X_train_fold) // batch_size,
            validation_data=(X_val_fold, y_val_fold),
            epochs=epochs,
            callbacks=[early_stopping],
            verbose=1
        )

        val_loss, val_acc = model.evaluate(X_val_fold, y_val_fold, verbose=0)
        fold_results.append({'fold': fold, 'val_loss': val_loss, 'val_acc': val_acc})
        fold_times.append(time.time() - start_time)
        model.save(f'results/models/densenet_model_fold_{fold}.h5')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_fold = fold

        all_histories.append(history.history)
        print(f'Fold {fold}: Accuracy={val_acc:.4f}, Loss={val_loss:.4f}')

    total_time = time.time() - total_start_time
    return fold_results, all_histories, best_fold, best_val_acc, total_time
