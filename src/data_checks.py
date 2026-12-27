import pandas as pd


def audit_and_clean(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  n_start = len(df)
  print(f"Исходное число строк: {n_start}")

  # 1. Типы данных
  df["snapshot_date"] = pd.to_datetime(df["snapshot_date"], errors="coerce")

  # 2. Подсчёт пропусков до очистки
  na_counts = df.isna().sum()
  print("\nПропуски до очистки:")
  print(na_counts[na_counts > 0] if na_counts.sum() > 0 else "Пропусков нет")

  # 3. Дубликаты (полные и по ключу товар + дата)
  dup_full = df.duplicated().sum()
  dup_key = df.duplicated(subset=["product_id", "snapshot_date"]).sum()
  print(f"\nПолных дубликатов: {dup_full}")
  print(f"Дубликатов по (product_id, snapshot_date): {dup_key}")
  if dup_key > 0:
    df = df.drop_duplicates(
        subset=["product_id", "snapshot_date"], keep="last"
    ).reset_index(drop=True)

  # 4. Обработка пропусков
  # Ключи и таргет: удаляем
  bad_core = (
      df[["product_id", "snapshot_date", "target_reviews_gain_7d"]]
      .isna()
      .any(axis=1)
  )
  print(f"Удалено строк с пустыми ключами/таргетом: {int(bad_core.sum())}")
  df = df.loc[~bad_core].copy()

  # Категориальные признаки: заглушка 'unknown'
  for col in ["category_slug", "brand"]:
    n_na = df[col].isna().sum()
    if n_na > 0:
      print(f"Заменено пропусков в {col} на 'unknown': {n_na}")
    df[col] = df[col].fillna("unknown").astype(str).str.strip()

  # price_ratio_to_cat: заполнение медианой внутри категории (без утечки лучше считать на train)
  n_ratio_na = df["price_ratio_to_cat"].isna().sum()
  if n_ratio_na > 0:
    print(f"Заменено пропусков в price_ratio_to_cat медианой: {n_ratio_na}")
    cat_med = df.groupby("category_slug")["price_ratio_to_cat"].transform(
        "median"
    )
    df["price_ratio_to_cat"] = (
        df["price_ratio_to_cat"]
        .fillna(cat_med)
        .fillna(df["price_ratio_to_cat"].median())
    )

  # 5. Выбросы / аномальные значения (только счётчик и проверка диапазонов)
  n_bad_price = int((df["min_price"] <= 0).sum())
  n_bad_rating = int(((df["rating"] < 0) | (df["rating"] > 5)).sum())
  n_neg_reviews = int((df["reviews_count"] < 0).sum())
  print(
      f"\nАномалии: min_price<=0: {n_bad_price}, rating вне [0,5]:"
      f" {n_bad_rating}, reviews_count<0: {n_neg_reviews}"
  )

  # 6. Автоматические проверки (останавливают расчёт при нарушении)
  assert len(df) >= 5000, f"Слишком мало строк после очистки: {len(df)}"
  assert df.isna().sum().sum() == 0, "Остались необработанные пропуски!"
  assert (
      df.duplicated(subset=["product_id", "snapshot_date"]).sum() == 0
  ), "Остались дубликаты по (product_id, snapshot_date)!"
  assert n_bad_price == 0, "Найдены товары с min_price <= 0!"
  assert n_bad_rating == 0, "Найден рейтинг вне диапазона [0, 5]!"
  assert n_neg_reviews == 0, "Найдено отрицательное число отзывов!"

  print(f"\nГотово. Итоговое число строк: {len(df)} (было {n_start})")
  return df


if __name__ == "__main__":
  raw = pd.read_csv("db/data.csv")
  clean = audit_and_clean(raw)