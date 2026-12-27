df["cohort_month"] = (
    df.groupby("product_id")["snapshot_date"]
    .transform("min")
    .dt.to_period("M")
    .astype(str)
)
df["has_gain"] = (df["target_reviews_gain_7d"] > 0).astype(int)

cohort_tbl = (
    df.groupby(["cohort_month", "month"])
    .agg(
        n=("product_id", "count"),
        mean_gain=("target_reviews_gain_7d", "mean"),
        share_gain=("has_gain", "mean"),
    )
    .reset_index()
)
print("\n[Когорты товаров по первому появлению]")
print(cohort_tbl.round(3).to_string(index=False))

pivot_gain = cohort_tbl.pivot(
    index="cohort_month", columns="month", values="mean_gain"
)
fig, ax = plt.subplots(figsize=(6, 3.5))
im = ax.imshow(pivot_gain.fillna(0).values, aspect="auto")
ax.set_xticks(range(len(pivot_gain.columns)))
ax.set_xticklabels(pivot_gain.columns)
ax.set_yticks(range(len(pivot_gain.index)))
ax.set_yticklabels(pivot_gain.index)
ax.set_title("Средний прирост отзывов по когортам товаров")
plt.colorbar(im, ax=ax, label="mean target_reviews_gain_7d")
plt.tight_layout()
plt.savefig("reports/05_cohorts.png", dpi=150)
plt.close()