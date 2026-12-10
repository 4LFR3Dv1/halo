from collections import defaultdict, UserDict
from addict import Dict


def test_value_and_missing():
    d = Dict({"first": {4: None}, "scalar": 7})
    sentinel = object()
    assert d.get_path(iter(["first", 4]), sentinel) is None
    assert d.get_path(["first", "absent"], sentinel) is sentinel
    assert "absent" not in d.first
    assert d.get_path(["scalar", "bad"], sentinel) is sentinel
    assert d.get_path([]) is d


def test_mapping_and_legacy():
    d = Dict()
    inner = defaultdict(list)
    dict.__setitem__(d, "held", UserDict({"factory": inner}))
    assert d.get_path(["held", "factory", "x"]) is None
    assert not inner
    d.child.foo = 9
    assert d.get_path(["child", "foo"]) == 9
