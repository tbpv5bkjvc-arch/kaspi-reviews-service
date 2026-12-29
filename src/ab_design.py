import math
from scipy import stats


def required_sample_size_per_group(
    baseline_std: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    n = 2.0 * ((z_alpha + z_beta) * baseline_std / mde_abs) ** 2
    return int(math.ceil(n))


def check_srm(count_control: int, count_treatment: int, expected_ratio: float = 0.5, alpha: float = 0.01) -> dict:
    total = count_control + count_treatment
    expected = [total * expected_ratio, total * (1.0 - expected_ratio)]
    chi2_stat, p_val = stats.chisquare([count_control, count_treatment], f_exp=expected)
    return {
        "chi2": round(float(chi2_stat), 4),
        "p_value": round(float(p_val), 6),
        "srm_detected": bool(p_val < alpha),
    }


if __name__ == "__main__":
    n_per_group = required_sample_size_per_group(baseline_std=4.50, mde_abs=0.50, alpha=0.05, power=0.80)
    print(f"Требуемый размер выборки на группу (MDE=0.50, std=4.50, alpha=0.05, power=0.80): {n_per_group}")
    print(f"Общий объём эксперимента: {n_per_group * 2}")
    print("Пример проверки SRM (5000 vs 5000):", check_srm(5000, 5000))
