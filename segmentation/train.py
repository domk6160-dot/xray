from .unet_model import build_unet
from sklearn.model_selection import KFold
import numpy as np

def train_unet_kfold(X, y, n_splits=5, epochs=50, batch_size=8):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        print(f"\nTraining fold {fold}/{n_splits}")
        model = build_unet()
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        loss, dice = model.evaluate(X_val, y_val, verbose=0)
        fold_results.append({'fold': fold, 'val_loss': loss, 'val_dice': dice})
        model.save(f"results/models/unet_fold_{fold}.h5")

    return fold_results
