import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

def get_gradcam_heatmap(model, img_array, last_conv_layer_name='conv5_block16_concat'):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = np.maximum(heatmap, 0) / (np.max(heatmap) + 1e-8)

    return cv2.resize(heatmap.numpy(), (224, 224))

def visualize_gradcam(model, X_test, y_test, output_dir="results/gradcam_results", num_samples=5):
    os.makedirs(output_dir, exist_ok=True)
    indices = np.random.choice(len(X_test), num_samples, replace=False)

    for idx in indices:
        img = X_test[idx]
        label = y_test[idx]
        heatmap = get_gradcam_heatmap(model, np.expand_dims(img, axis=0))

        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        superimposed = cv2.addWeighted(np.uint8(255 * img), 0.6, heatmap_colored, 0.4, 0)

        plt.figure(figsize=(10, 3))
        plt.subplot(1, 3, 1); plt.imshow(img); plt.title(f"Original (Label={label})"); plt.axis("off")
        plt.subplot(1, 3, 2); plt.imshow(heatmap, cmap='jet'); plt.title("Heatmap"); plt.axis("off")
        plt.subplot(1, 3, 3); plt.imshow(superimposed); plt.title("Superimposed"); plt.axis("off")
        plt.show()

        cv2.imwrite(os.path.join(output_dir, f"gradcam_{idx}.png"), cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR))
