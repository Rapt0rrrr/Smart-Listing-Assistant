from pathlib import Path
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from db import get_training_data
from embeddings import encode_texts

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "catboost_price.cbm"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Объединяет табличные признаки с текстовыми эмбеддингами PyTorch."""
    df = df.copy()
    df["description"] = df["description"].fillna("")
    df["brand"] = df["brand"].fillna("unknown")
    df["transmission"] = df["transmission"].fillna("unknown")

    print("Генерация текстовых эмбеддингов через PyTorch...")
    emb_matrix = encode_texts(df["description"].tolist())
    emb_cols = [f"emb_{i}" for i in range(emb_matrix.shape[1])]
    emb_df = pd.DataFrame(emb_matrix, columns=emb_cols, index=df.index)

    features = pd.concat(
        [df[["brand", "year", "mileage", "transmission"]], emb_df],
        axis=1,
    )
    return features


def train_model():
    df = get_training_data()
    print(f"Загружено строк из SQLite: {len(df)}")

    X = build_features(df)
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    cat_features = ["brand", "transmission"]
    model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        random_seed=42,
        verbose=100,
    )

    print("Обучение CatBoostRegressor...")
    model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
    )

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("\n--- Результаты оценки (Sklearn) ---")
    print(f"MAE (средняя ошибка): {mae:,.0f} руб.")
    print(f"R2 score: {r2:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"Модель сохранена в: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
