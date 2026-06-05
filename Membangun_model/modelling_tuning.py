import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import numpy as np
import json
import os

# ── Konfigurasi ──────────────────────────────────────────────
TRAIN_PATH = "./Membangun_model/dataset_preprocessing/train_processed.csv"
TEST_PATH  = "./Membangun_model/dataset_preprocessing/test_processed.csv"
TARGET_COL = "SalePrice"
# ─────────────────────────────────────────────────────────────

def load_data(train_path, test_path, target_col):
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)
    X_train = train.drop(columns=[target_col])
    y_train = train[target_col]
    X_test  = test.drop(columns=[target_col])
    y_test  = test[target_col]
    return X_train, y_train, X_test, y_test

def save_feature_importance_plot(model, feature_names, top_n=20):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    plt.figure(figsize=(12, 6))
    plt.title(f"Top {top_n} Feature Importances - House Price Prediction")
    plt.bar(range(top_n), importances[indices], align="center", color="steelblue")
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    path = "feature_importance.png"
    plt.savefig(path, dpi=100)
    plt.close()
    return path

def save_prediction_plot(y_test, y_pred):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.4, color="steelblue", s=20)
    mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect Prediction')
    plt.xlabel("Actual SalePrice (log)")
    plt.ylabel("Predicted SalePrice (log)")
    plt.title("Actual vs Predicted - House Price")
    plt.legend()
    plt.tight_layout()
    path = "actual_vs_predicted.png"
    plt.savefig(path, dpi=100)
    plt.close()
    return path

def save_residual_plot(y_test, y_pred):
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred, residuals, alpha=0.4, color="coral", s=20)
    plt.axhline(y=0, color='black', linestyle='--', lw=1.5)
    plt.xlabel("Predicted SalePrice (log)")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.tight_layout()
    path = "residual_plot.png"
    plt.savefig(path, dpi=100)
    plt.close()
    return path

def main():
    X_train, y_train, X_test, y_test = load_data(TRAIN_PATH, TEST_PATH, TARGET_COL)
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    # Hyperparameter grid
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 15, 30],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", 0.3]
    }

    print("\n🔍 Melakukan Hyperparameter Tuning (GridSearchCV)...")
    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_model  = grid_search.best_estimator_
    print(f"\n✅ Best Params: {best_params}")

    mlflow.set_experiment("HousePrice_Regression_Tuning")

    with mlflow.start_run(run_name="RandomForest_HyperparamTuning"):

        # ── Manual Logging: Parameters ────────────────────────
        mlflow.log_params(best_params)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("dataset", "House Prices (train/test split)")
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_train_samples", X_train.shape[0])
        mlflow.log_param("n_test_samples", X_test.shape[0])

        # ── Prediksi ──────────────────────────────────────────
        y_pred       = best_model.predict(X_test)
        y_train_pred = best_model.predict(X_train)

        # ── Manual Logging: Metrics ───────────────────────────
        rmse       = np.sqrt(mean_squared_error(y_test, y_pred))
        mae        = mean_absolute_error(y_test, y_pred)
        r2         = r2_score(y_test, y_pred)
        mse        = mean_squared_error(y_test, y_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        train_r2   = r2_score(y_train, y_train_pred)
        # Karena SalePrice sudah log-transform, hitung juga RMSLE asli
        rmsle = np.sqrt(np.mean((y_pred - y_test) ** 2))

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2_score", r2)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmsle", rmsle)
        mlflow.log_metric("train_rmse", train_rmse)
        mlflow.log_metric("train_r2_score", train_r2)
        mlflow.log_metric("best_cv_r2", grid_search.best_score_)
        mlflow.log_metric("overfit_gap", train_r2 - r2)

        print(f"\n=== Hasil Evaluasi ===")
        print(f"RMSE        : {rmse:.4f}")
        print(f"MAE         : {mae:.4f}")
        print(f"R2 Score    : {r2:.4f}")
        print(f"RMSLE       : {rmsle:.4f}")
        print(f"CV R2 Best  : {grid_search.best_score_:.4f}")
        print(f"Overfit Gap : {train_r2 - r2:.4f}")

        # ── Log Model ─────────────────────────────────────────
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        # ── Artefak 1: Feature Importance Plot ────────────────
        fi_path = save_feature_importance_plot(best_model, list(X_train.columns))
        mlflow.log_artifact(fi_path, artifact_path="plots")
        os.remove(fi_path)

        # ── Artefak 2: Actual vs Predicted Plot ───────────────
        pred_path = save_prediction_plot(y_test, y_pred)
        mlflow.log_artifact(pred_path, artifact_path="plots")
        os.remove(pred_path)

        # ── Artefak 3: Residual Plot ──────────────────────────
        res_path = save_residual_plot(y_test, y_pred)
        mlflow.log_artifact(res_path, artifact_path="plots")
        os.remove(res_path)

        # ── Artefak 4: Best Params JSON ───────────────────────
        params_path = "best_params.json"
        with open(params_path, "w") as f:
            json.dump({**best_params, "cv_best_r2": grid_search.best_score_}, f, indent=2)
        mlflow.log_artifact(params_path, artifact_path="configs")
        os.remove(params_path)

    print("\n✅ Tuning selesai! Jalankan 'mlflow ui' untuk melihat hasilnya.")

if __name__ == "__main__":
    main()
