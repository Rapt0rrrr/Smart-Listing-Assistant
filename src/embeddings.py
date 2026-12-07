import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "cointegrated/rubert-tiny2"

# Загружаем токенизатор и предобученную нейросеть на PyTorch
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()  # Переводим модель в режим предсказания


def get_text_embedding(text: str) -> np.ndarray:
    """Превращает текст объявления в числовой вектор длиной 312 с помощью PyTorch."""
    if not text or not isinstance(text, str):
        return np.zeros(312, dtype=np.float32)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True,
    )
    with torch.no_grad():
        outputs = model(**inputs)

    # Усредняем векторы по всем токенам предложения
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return embedding


def encode_texts(texts: list[str]) -> np.ndarray:
    """Кодирует список текстов в матрицу эмбеддингов."""
    return np.vstack([get_text_embedding(t) for t in texts])


if __name__ == "__main__":
    vec = get_text_embedding("Один владелец, идеальное состояние, без ДТП")
    print(f"Размерность вектора: {vec.shape}")
    print(f"Первые 5 чисел: {vec[:5]}")
