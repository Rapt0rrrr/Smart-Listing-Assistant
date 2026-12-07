import sqlite3
import random
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "listings.db"

def get_connection():
    """Создает подключение к базе данных SQLite."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def generate_mock_data(n_rows: int = 600) -> pd.DataFrame:
    """Генерирует реалистичный датасет объявлений об авто для обучения."""
    random.seed(42)
    brands = {
        "Toyota": 1_600_000,
        "Kia": 1_250_000,
        "Hyundai": 1_200_000,
        "Lada": 650_000,
        "Volkswagen": 1_450_000,
        "BMW": 2_500_000,
    }
    transmissions = ["АКПП", "МКПП", "Вариатор", "Робот"]
    descriptions = [
        "Один владелец, родной пробег, без ДТП, обслуживалась у дилера.",
        "Хорошее техническое состояние, есть пара окрасов, вложений не требует.",
        "Идеальное состояние, гаражное хранение, два комплекта резины.",
        "Требует небольшого ремонта по кузову, двигатель и коробка в норме.",
        "Срочная продажа! Полная комплектация, кожаный салон, климат-контроль.",
        "Сел и поехал, все расходники заменены вовремя, чистый салон.",
    ]

    rows = []
    for _ in range(n_rows):
        brand = random.choice(list(brands.keys()))
        base_price = brands[brand]
        year = random.randint(2010, 2024)
        mileage = max(5_000, (2025 - year) * random.randint(12_000, 22_000))
        transmission = random.choice(transmissions)
        desc = random.choice(descriptions)

        # Рассчитываем цену с учетом года, пробега, коробки и текста
        price = base_price + (year - 2017) * 95_000 - mileage * 1.8
        if transmission == "АКПП":
            price += 80_000
        if "Идеальное" in desc or "Один владелец" in desc:
            price += 70_000
        if "Требует небольшого ремонта" in desc:
            price -= 110_000

        price = max(250_000, round(price + random.randint(-45_000, 45_000), -3))
        rows.append({
            "brand": brand,
            "year": year,
            "mileage": mileage,
            "transmission": transmission,
            "description": desc,
            "price": price,
        })

    return pd.DataFrame(rows)


def init_db():
    """Создает таблицы listings и predictions_log и наполняет базу данными."""
    conn = get_connection()
    df = generate_mock_data(600)
    # Сохраняем датасет в SQL-таблицу listings
    df.to_sql("listings", conn, if_exists="replace", index=False)

    # Создаем таблицу для логирования работы приложения
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            brand TEXT,
            year INTEGER,
            mileage INTEGER,
            transmission TEXT,
            raw_notes TEXT,
            predicted_price REAL,
            generated_ad TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()
    print(f"База данных успешно создана: {DB_PATH} ({len(df)} записей)")


def get_training_data() -> pd.DataFrame:
    """Забирает очищенные данные для обучения с помощью SQL-запроса."""
    conn = get_connection()
    query = """
        SELECT brand, year, mileage, transmission, description, price
        FROM listings
        WHERE price > 100000 AND year >= 2010
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def save_log(brand: str, year: int, mileage: int, transmission: str,
             raw_notes: str, predicted_price: float, generated_ad: str):
    """Сохраняет запрос пользователя и ответ моделей в SQLite."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO predictions_log (brand, year, mileage, transmission, raw_notes, predicted_price, generated_ad)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (brand, year, mileage, transmission, raw_notes, predicted_price, generated_ad))
    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    sample = get_training_data()
    print(sample.head())
