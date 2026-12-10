import pytest
from humanize import natural_list

@pytest.mark.parametrize(("items","limit","want"),[([],0,""),(["a","b"],0,"2 more"),(["a"],1,"a"),(["a","b"],2,"a and b"),(["a","b"],1,"a and 1 more"),(["a",2,3,4],2,"a, 2 and 2 more"),([0,None],None,"0 and None")])
def test_summary(items,limit,want):
    assert natural_list(iter(items),limit=limit)==want

def test_hidden_conversion():
    class Hidden:
        def __str__(self): raise AssertionError("not displayed")
    assert natural_list(iter([1,Hidden(),Hidden()]),limit=1)=="1 and 2 more"

@pytest.mark.parametrize(("limit","exc"),[(-1,ValueError),(True,TypeError),(1.1,TypeError),("2",TypeError)])
def test_validation_before_read(limit,exc):
    class Never:
        def __iter__(self): raise AssertionError("read")
    with pytest.raises(exc): natural_list(Never(),limit=limit)

def test_bounded_retention():
    import weakref
    alive=weakref.WeakSet()
    class Item: pass
    def stream():
        for _ in range(40):
            obj=Item()
            alive.add(obj)
            assert len(alive)<7
            yield obj
    assert natural_list(stream(),limit=0)=="40 more"
