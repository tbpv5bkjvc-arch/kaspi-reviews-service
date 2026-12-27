import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

df = pd.read_csv("db/data.csv")
df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
df["month"] = df["snapshot_date"].dt.to_period("M").astype(str)

# 1. График: распределение целевой переменной
fig, ax = plt.subplots(figsize=(7, 4))
clipped = df["target_reviews_gain_7d"].clip(upper=df["target_reviews_gain_7d"].quantile(0.99))
ax.hist(clipped, bins=30, edgecolor="black")
ax.set_title("Распределение прироста отзывов за 7 дней (до 99-го перцентиля)")
ax.set_xlabel("target_reviews_gain_7d")
ax.set_ylabel("Число строк")
plt.tight_layout()
plt.savefig("reports/01_target_dist.png", dpi=150)
plt.close()

zero_share = (df["target_reviews_gain_7d"] == 0).mean() * 100
print(f"[График 1] Доля нулевого прироста: {zero_share:.1f}%, среднее: {df['target_reviews_gain_7d'].mean():.3f}, медиана: {df['target_reviews_gain_7d'].median():.1f}, max: {df['target_reviews_gain_7d'].max()}")

# 2. График: топ-10 категорий по среднему приросту отзывов
top_cats = df.groupby("category_slug")["target_reviews_gain_7d"].agg(["count", "mean"]).query("count >= 50").sort_values("mean", ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 4))
top_cats["mean"].sort_values().plot(kind="barh", ax=ax)
ax.set_title("Топ-10 категорий по среднему приросту отзывов (n >= 50)")
ax.set_xlabel("Средний target_reviews_gain_7d")
plt.tight_layout()
plt.savefig("reports/02_top_categories.png", dpi=150)
plt.close()
print("\n[График 2] Топ-5 категорий (n, mean):\n", top_cats.head(5).round(3))

# 3. График: динамика по датам (снимкам) / месяцам
by_date = df.groupby("month")["target_reviews_gain_7d"].agg(["count", "mean"])
fig, ax = plt.subplots(figsize=(7, 4))
by_date["mean"].plot(kind="bar", ax=ax)
ax.set_title("Средний прирост отзывов по месяцам")
ax.set_ylabel("Средний target_reviews_gain_7d")
plt.tight_layout()
plt.savefig("reports/03_by_month.png", dpi=150)
plt.close()
print("\n[График 3] По месяцам:\n", by_date.round(3))

# 4. График: срез по рейтингу и предыдущему приросту (признак инерции)
df["has_prev_gain"] = np.where(df["reviews_gain_prev_7d"] > 0, "Был прирост (>0)", "Не было прироста (0)")
df["price_seg"] = pd.qcut(df["min_price"], q=3, labels=["Низкая цена", "Средняя цена", "Высокая цена"])
df["rating_seg"] = np.where(df["rating"] >= 4.7, "Высокий рейтинг (>=4.7)", "Остальные (<4.7)")

seg_prev = df.groupby("has_prev_gain")["target_reviews_gain_7d"].agg(["count", "mean"])
fig, ax = plt.subplots(figsize=(6, 4))
seg_prev["mean"].plot(kind="bar", ax=ax)
ax.set_title("Прирост за 7 дней в зависимости от прироста на прошлой неделе")
ax.set_ylabel("Средний target_reviews_gain_7d")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/04_prev_gain_slice.png", dpi=150)
plt.close()
print("\n[График 4] Срез has_prev_gain:\n", seg_prev.round(3))

# Срезы и проверка парадокса Симпсона (сохраняется ли эффект has_prev_gain внутри ценовых сегментов)
print("\n[Проверка парадокса Симпсона: has_prev_gain внутри ценовых сегментов]")
simpson = df.groupby(["price_seg", "has_prev_gain"], observed=True)["target_reviews_gain_7d"].agg(["count", "mean"])
print(simpson.round(3))

# Блок 4: 2 заранее сформулированные гипотезы (alpha = 0.05)
# H1: Товары с приростом отзывов на прошлой неделе имеют другой средний прирост за следующие 7 дней.
# H2: Товары с высоким рейтингом (>=4.7) имеют другой средний прирост отзывов, чем товары с рейтингом <4.7.
def bootstrap_diff_ci(a, b, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(a, size=len(a), replace=True).mean() - rng.choice(b, size=len(b), replace=True).mean()
    return np.percentile(diffs, [2.5, 97.5])

g1_a = df.loc[df["reviews_gain_prev_7d"] > 0, "target_reviews_gain_7d"].values
g1_b = df.loc[df["reviews_gain_prev_7d"] == 0, "target_reviews_gain_7d"].values
_, p1 = stats.ttest_ind(g1_a, g1_b, equal_var=False)
ci1 = bootstrap_diff_ci(g1_a, g1_b)

g2_a = df.loc[df["rating"] >= 4.7, "target_reviews_gain_7d"].values
g2_b = df.loc[df["rating"] < 4.7, "target_reviews_gain_7d"].values
_, p2 = stats.ttest_ind(g2_a, g2_b, equal_var=False)
ci2 = bootstrap_diff_ci(g2_a, g2_b)

_, p_adj, _, _ = multipletests([p1, p2], alpha=0.05, method="holm")

print("\n[Гипотезы (Welch t-test + поправка Холма, 95% ДИ бутстрепом)]")
print(f"H1 (prev_gain>0 vs ==0): diff={g1_a.mean()-g1_b.mean():.4f}, 95% CI=[{ci1[0]:.4f}; {ci1[1]:.4f}], p_raw={p1:.4e}, p_holm={p_adj[0]:.4e}")
print(f"H2 (rating>=4.7 vs <4.7): diff={g2_a.mean()-g2_b.mean():.4f}, 95% CI=[{ci2[0]:.4f}; {ci2[1]:.4f}], p_raw={p2:.4e}, p_holm={p_adj[1]:.4e}")
