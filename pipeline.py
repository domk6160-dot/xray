from segmentation.unet_model import build_unet, dice_coefficient
from classification.train import run_training
from classification.evaluation import evaluate_best_model

def main():
    # TODO: ใส่ขั้นตอนโหลดข้อมูล segmentation และ classification ที่เตรียมไว้
    print("Step 1: Segmentation (U-Net)...")
    # seg_model = build_unet()
    # ...

    print("\nStep 2: Classification (DenseNet)...")
    # best_model_path = run_training(X, y)

    print("\nStep 3: Evaluation...")
    # evaluate_best_model(best_model_path, X_test, y_test)

if __name__ == "__main__":
    main()
