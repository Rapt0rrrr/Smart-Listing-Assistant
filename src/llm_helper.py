import os
from pathlib import Path
from dotenv import load_dotenv
from gigachat import GigaChat

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


def generate_ad_text(
    brand: str,
    year: int,
    mileage: int,
    transmission: str,
    raw_notes: str,
    predicted_price: float,
) -> str:
    """Генерирует продающее объявление с помощью GigaChat на основе данных и оценки модели."""
    credentials = os.getenv("GIGACHAT_CREDENTIALS")

    if not credentials:
        return (
            "⚠️ Ключ GIGACHAT_CREDENTIALS не найден в файле .env.\n\n"
            f"Черновик объявления: Продается {brand} {year} года, пробег {mileage:,} км, "
            f"коробка {transmission}. {raw_notes}"
        )

    prompt = f"""
Ты — опытный помощник по составлению объявлений на Авито.
Составь привлекательное, честное и структурированное объявление о продаже автомобиля на основе данных:
- Марка: {brand}
- Год выпуска: {year}
- Пробег: {mileage:,} км
- Коробка передач: {transmission}
- Заметки владельца: {raw_notes}
- Оценка рыночной стоимости (рассчитана ML-моделью): {predicted_price:,.0f} руб.

Формат ответа:
1. Цепляющий заголовок.
2. Краткое структурированное описание со списком преимуществ (без выдуманных фактов, опирайся только на заметки владельца).
3. В конце дай 2 коротких совета продавцу, как быстрее продать авто по указанной цене.
"""

    try:
        with GigaChat(credentials=credentials, verify_ssl_certs=False) as giga:
            # Получаем список моделей, доступных именно для вашего ключа, и берем первую
            available_models = [m.id_ for m in giga.get_models().data]
            target_model = "GigaChat-3-Ultra" if "GigaChat-3-Ultra" in available_models else available_models[0]

            response = giga.chat({"model": target_model, "messages": [{"role": "user", "content": prompt}]})
            return response.choices[0].message.content
    except Exception as e:
        return f"Не удалось сгенерировать текст через GigaChat (ошибка: {e})."

