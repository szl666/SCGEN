import pickle

import pytest

from scgen.indexed_wyckoff import OrbitAssignments
from scgen.wyckoff import Group, list_wyckoff_combinations


@pytest.mark.parametrize(
    "sg,counts",
    [(1, [4, 3]), (2, [2, 2]), (191, [3, 4, 2]), (129, [8, 4, 2]), (47, [3, 2, 2]), (75, [3, 2, 1])],
)
def test_same_order_and_initial_assignment(sg, counts):
    from scgen.initial_sco_candidate import _initial_assignment_index

    g = Group(sg)
    plain = list_wyckoff_combinations(g, counts, quick=True)
    seq = OrbitAssignments(g, counts)
    assert plain and len(plain) == len(seq)
    assert list(seq) == plain
    assert seq[-1] == plain[-1]
    with pytest.raises(IndexError):
        seq[len(plain)]
    with pytest.raises(IndexError):
        seq[-1 - len(plain)]
    for j in {0, len(plain) // 2, len(plain) - 1}:
        assert _initial_assignment_index(seq, plain[j]) == _initial_assignment_index(plain, plain[j])
    item = seq[0]
    item[0][0].clear()
    assert pickle.loads(pickle.dumps(seq))[0] == plain[0]


def test_appended_assignment_only_if_missing():
    g = Group(2)
    seq = OrbitAssignments(g, [2, 1])
    n = len(seq)
    seq.include(seq[0])
    assert len(seq) == n
    special = [[["x,y,z", "-x,-y,-z"]], [["1/7,0,0"]]]
    seq.include(special)
    assert seq[-1] == special and len(seq) == n + 1 and seq.initial_index(special) == n


@pytest.mark.parametrize(
    "sg,counts,n", [(129, [104, 8, 104], 153755728), (191, [23, 7, 23, 3, 24], 12552552)]
)
def test_large_cases_do_not_materialize_the_product(sg, counts, n):
    from scgen.wyckoff import count_wyckoff_combinations

    g = Group(sg)
    seq = OrbitAssignments(g, counts)
    assert len(seq) == count_wyckoff_combinations(g, counts, quick=True) == n
    for j in (0, 54321, n // 2, n - 1):
        a = seq[j]
        assert [sum(map(len, species)) for species in a] == counts
        assert seq.initial_index(a) == j
    assert len(pickle.dumps(seq)) < 4000000


@pytest.mark.parametrize("sg,counts", [(129, [104, 8, 104]), (191, [23, 7, 23, 3, 24])])
def test_large_cartesian_prefix_is_unchanged(sg, counts):
    g = Group(sg)
    seq = OrbitAssignments(g, counts)
    original = list_wyckoff_combinations(g, counts, quick=True, _stop_after=125)
    assert len(original) == 125
    assert original == [seq[i] for i in range(len(original))]


def test_startup_draws_only_a_bounded_prefix_for_large_assignment_sets(monkeypatch):
    import numpy as np

    from scgen import wyckoff
    from scgen.feasible_candidates import _assignment_order

    rng = np.random.default_rng
    n = 153755728
    order = _assignment_order(rng(42), n, 8192)
    assert len(set(order)) == len(order) == 8192
    assert min(order) >= 0 and max(order) < n
    assert order == _assignment_order(rng(42), n, 8192)
    assert _assignment_order(rng(42), 24, 10) == rng(42).permutation(24).tolist()
    monkeypatch.setattr(wyckoff, "MAX_UNCAPPED_CANDIDATES", 0)
    assert sorted(_assignment_order(rng(42), 150, 180)) == list(range(150))
