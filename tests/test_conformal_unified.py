import numpy as np

import vgx.conformal_unified as U


def test_bh_select_matches_definition():
    rng = np.random.default_rng(0)
    s_cal = rng.random(60); y_cal = (rng.random(60) < .6).astype(int)
    s_test = rng.random(40)
    a = U.bh_select(s_cal, y_cal, s_test, 0.2)
    null = s_cal[y_cal == 0]
    p = np.array([(1+(null >= s).sum())/(len(s_cal)+1) for s in s_test])
    ps = np.sort(p); m = len(p)
    ks = [k for k in range(1, m+1) if ps[k-1] <= 0.2*k/m]
    want = p <= 0.2*max(ks)/m if ks else np.zeros(m, bool)
    assert np.array_equal(a, want)


def test_failed_scores_never_certified():
    s_cal = np.array([.9, .8, .1, .2]); y_cal = np.array([1, 1, 0, 0])
    s_test = np.array([U.FAIL, .95])
    assert not U.bh_select(s_cal, y_cal, s_test, 0.9)[0]
    assert not U.fpr_select(s_cal, y_cal, s_test, 0.9)[0]
    assert not U.certify('point', 'fdr', s_cal, y_cal, s_test, 0.9)[0]


def test_point_threshold_respects_cal_estimate_and_ties():
    s = np.array([.9, .9, .8, .7, .6]); y = np.array([1, 0, 1, 1, 0])
    # releasing the tie at .9 gives 1 error in 2; with .8 and .7 it is 1 in 4
    assert U.point_threshold(s, y, 0.25, 'fdr') == .7
    assert U.point_threshold(s, y, 0.2, 'fdr') is None
    # FPR: wrong total 2; 1 wrong released allowed at alpha .5
    assert U.point_threshold(s, y, 0.5, 'fpr') == .7


def test_fdr_control_on_exchangeable_scores():
    rng = np.random.default_rng(1)
    fdps = []
    for _ in range(400):
        y = (rng.random(200) < .7).astype(int)
        s = y*.3+rng.random(200)
        a = U.bh_select(s[:100], y[:100], s[100:], 0.1)
        fdps.append(((a & (y[100:] == 0)).sum()/a.sum()) if a.any() else 0.0)
    assert np.mean(fdps) <= 0.1+2*np.std(fdps)/np.sqrt(len(fdps))


def test_choose_kappa_meets_budget():
    rng = np.random.default_rng(2)
    cm = np.minimum.accumulate(rng.random((50, 5)), axis=1)
    C = rng.random((50, 5))
    for B in (0.0, 0.3, 1.0, 10.0):
        k = U.choose_kappa(cm, C, B, 50)
        assert (C*(k < cm)).sum()/50 <= B+1e-12


def test_split_is_a_partition_and_respects_groups():
    rows = [{'item_id': f't{i}'} for i in range(100)]
    groups = {f't{i}': f'g{i//4}' for i in range(100)}
    fit, cal, test = U.split(rows, groups, np.random.default_rng(3))
    allx = np.r_[fit, cal, test]
    assert sorted(allx.tolist()) == list(range(100))
    for part in (fit, cal, test):
        gs = {groups[f't{i}'] for i in part}
        for other in (fit, cal, test):
            if other is not part:
                assert not gs & {groups[f't{i}'] for i in other}
