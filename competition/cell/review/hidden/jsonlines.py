from jsonlines import Reader
import pytest
def test_filtered_resume():
    r = Reader(iter(["bad","1","null","2","3"]))
    assert list(r.iter(skip_invalid=True, limit=2)) == [1,2]
    assert r.read() == 3
def test_zero_negative():
    r = Reader(["4"])
    assert list(r.iter(limit=0)) == []
    with pytest.raises(ValueError): list(r.iter(limit=-1))
    assert list(r) == [4]
