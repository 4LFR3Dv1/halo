import pytest
from sortedcontainers import SortedList, SortedKeyList


@pytest.mark.parametrize("keyed", [False, True])
def test_order(keyed):
    data = [3, -2, 2, 1, -4, 3]
    sl = SortedKeyList(data, key=abs) if keyed else SortedList(data)
    for method in ([sl.irange, sl.irange_key] if keyed else [sl.irange]):
        for reverse in (False, True):
            for flags in ((True, False), (False, True), (True, True)):
                expected = list(method(1, 3, inclusive=flags, reverse=reverse))
                for n in (0, 2, 9, None):
                    actual = method(1, 3, inclusive=flags, reverse=reverse, limit=n)
                    assert iter(actual) is actual
                    assert list(actual) == expected[:n]


def test_empty_invalid_and_keyword():
    for sl in (SortedList(), SortedKeyList(key=abs)):
        for method in ([sl.irange, sl.irange_key] if isinstance(sl, SortedKeyList) else [sl.irange]):
            with pytest.raises(ValueError):
                list(method(limit=-1))
            with pytest.raises(TypeError):
                list(method(None, None, (True, True), False, 2))
