import pytest
from bidict import bidict, OnDup, DROP_NEW, DuplicationError


def test_forms_and_legacy():
    d = bidict()
    d.putall({"v1": 1}, swap_pairs=True)
    d.putall(iter([("v2", 2), ("v3", 3)]), swap_pairs=True)
    d.putall([(4, "v4")])
    assert dict(d) == {n: f"v{n}" for n in range(1,5)}


def test_atomic_and_policy():
    d = bidict({7: "old"})
    inv = d.inverse
    with pytest.raises(DuplicationError):
        d.putall(iter([("one", 1), ("old", 9)]), swap_pairs=True)
    assert dict(d) == {7: "old"} and dict(inv) == {"old": 7}
    d.putall(iter([("one", 1), ("old", 9)]), OnDup(DROP_NEW, DROP_NEW), swap_pairs=True)
    assert dict(inv) == {"old": 7, "one": 1}
