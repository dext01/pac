"""
Генерация синтетических данных о продажах.
Временной ряд с трендом, сезонностью и случайным шумом.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Воспроизводимость результатов
np.random.seed(42)

# Параметры генерации
N_DAYS = 365
START_DATE = "2023-01-01"
PRODUCTS = ["product_A", "product_B", "product_C"]

def generate_sales_series(n_days: int, seed_offset: int = 0) -> np.ndarray:
    """
    Генерирует временной ряд продаж с заданными компонентами.

    Args:
        n_days: количество дней
        seed_offset: смещение для воспроизводимости разных продуктов

    Returns:
        Массив значений продаж
    """
    np.random.seed(42 + seed_offset)
    t = np.arange(n_days)

    # Восходящий тренд
    trend = 50 + 0.15 * t

    # Сезонность (годовой цикл через синусоиду)
    seasonality = 20 * np.sin(2 * np.pi * t / 365) + 10 * np.sin(4 * np.pi * t / 365)

    # Случайный шум
    noise = np.random.normal(0, 5, n_days)

    sales = trend + seasonality + noise

    # Продажи не могут быть отрицательными
    sales = np.clip(sales, 0, None)

    return np.round(sales, 2)


def main():
    dates = pd.date_range(start=START_DATE, periods=N_DAYS, freq="D")

    records = []
    for i, product in enumerate(PRODUCTS):
        sales = generate_sales_series(N_DAYS, seed_offset=i * 10)
        for date, sale in zip(dates, sales):
            records.append({
                "date": date.strftime("%Y-%m-%d"),
                "product": product,
                "sales": sale,
            })

    df = pd.DataFrame(records)
    df = df.sort_values(["date", "product"]).reset_index(drop=True)

    output_path = Path(__file__).parent / "sales_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Датасет сохранён: {output_path}")
    print(f"Размер: {df.shape[0]} строк × {df.shape[1]} столбцов")
    print(df.head(10).to_string())


if __name__ == "__main__":
    main()
