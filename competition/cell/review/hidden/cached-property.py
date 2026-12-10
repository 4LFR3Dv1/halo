import pytest
import cached_property as cp
@pytest.mark.parametrize("decorator",[cp.cached_property,cp.threaded_cached_property])
def test_invalidate(decorator):
    hits=[]
    class C:
        @decorator
        def result(self):
            hits.append(self)
            return None
    a,b=C(),C()
    assert C.result.invalidate(a) is False and hits==[]
    assert a.result is b.result is None
    assert C.result.invalidate(a) is True
    assert C.result.invalidate(a) is False
    assert b.result is a.result is None
    assert hits==[a,b,a]
