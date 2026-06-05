import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

TRAIN_PATH = "./Membangun_model/dataset_preprocessing/train_processed.csv"
TEST_PATH  = "./Membangun_model/dataset_preprocessing/test_processed.csv"
TARGET_COL = "SalePrice"

def load_data(train_path, test_path, target_col):
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)
    X_train = train.drop(columns=[target_col])
    y_train = train[target_col]
    X_test  = test.drop(columns=[target_col])
    y_test  = test[target_col]
    return X_train, y_train, X_test, y_test

def main():
    X_train, y_train, X_test, y_test = load_data(TRAIN_PATH, TEST_PATH, TARGET_COL)
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"Target: '{TARGET_COL}' (log-transformed SalePrice)")

    mlflow.set_experiment("HousePrice_Regression")
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="RandomForest_Baseline"):
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)
        r2   = r2_score(y_test, y_pred)

        print(f"\n=== Hasil Evaluasi ===")
        print(f"RMSE : {rmse:.4f}")
        print(f"MAE  : {mae:.4f}")
        print(f"R2   : {r2:.4f}")

    print("\n✅ Selesai! Jalankan 'mlflow ui' untuk melihat hasilnya.")

if __name__ == "__main__":
    main()
