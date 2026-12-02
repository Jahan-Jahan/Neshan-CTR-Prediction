"""Unit tests for the online logic that need no trained artifacts (they run in CI)."""
from src.online import OnlineState
from src.parity_check import check_rolling_scale


def test_online_rolling_scale_matches_the_offline_vectorised_version():
    assert check_rolling_scale() < 1e-9


def test_rolling_scale_is_neutral_without_history():
    assert OnlineState().rolling_scale(10, window_h=24) == 1.0


def test_rolling_scale_rescales_towards_the_observed_ctr_and_is_clipped():
    st = OnlineState()
    for i in range(100):                                  # hour 0: model predicts 0.20 but only 10% are clicked
        st.update(1, 1, "q", int(i < 10), hour_idx=0, raw_p=0.20)
    assert abs(st.rolling_scale(1, window_h=24) - 0.5) < 1e-9          # 0.10 / 0.20
    far = OnlineState()
    for _ in range(50):
        far.update(1, 1, "q", 1, hour_idx=0, raw_p=0.01)               # ratio 100 -> clipped to 2.0
    assert far.rolling_scale(1, window_h=24) == 2.0


def test_state_counts_every_group_and_the_global_totals():
    st = OnlineState()
    st.update(7, 3, "pizza", 1)
    st.update(7, 3, "pizza", 0)
    st.update(8, 3, "pizza", 0)
    assert st.counts["pt"][7] == [2, 1]
    assert st.counts["cat"][3] == [3, 1]
    assert st.counts["term"]["pizza"] == [3, 1]
    assert st.counts["pt_term"][(7, "pizza")] == [2, 1]
    assert st.counts["cat_term"][(3, "pizza")] == [3, 1]
    assert (st.n, st.clicks) == (3, 1)
