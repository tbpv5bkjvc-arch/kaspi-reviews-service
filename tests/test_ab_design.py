from src.ab_design import check_srm, required_sample_size_per_group


def test_required_sample_size_positive():
    n = required_sample_size_per_group(baseline_std=4.5, mde_abs=0.5)
    assert n > 0


def test_check_srm_balanced():
    res = check_srm(5000, 5000)
    assert res["srm_detected"] is False


def test_check_srm_imbalanced():
    res = check_srm(5300, 4700)
    assert res["srm_detected"] is True
