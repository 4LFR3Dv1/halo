import pytest
from toolz import partition_all
from toolz.curried import partition_all as curry_pages

@pytest.mark.parametrize("pages",[lambda seq: partition_all(2,seq),curry_pages(2)])
def test_pull_count(pages):
    pulled=[]
    def source():
        for i in range(5):
            pulled.append(i)
            yield i
    it=iter(pages(source()))
    assert not pulled
    assert next(it)==(0,1) and pulled==[0,1]
    assert next(it)==(2,3) and pulled==[0,1,2,3]
    assert list(it)==[(4,)]

def test_error_timing():
    def stream():
        yield 1
        raise ValueError("bad next page")
    pages=partition_all(1,stream())
    assert next(pages)==(1,)
    with pytest.raises(ValueError): next(pages)

def test_opaque_tail_and_bad_length():
    class Value:
        def __eq__(self, other): raise AssertionError()
    x=Value()
    assert [len(p) for p in partition_all(3,iter([x]*4))]==[3,1]
    class Bad(list):
        def __len__(self): return 2
    with pytest.raises(LookupError): list(partition_all(3,Bad([1,2,3,4])))
    assert list(partition_all(3,()))==[]
