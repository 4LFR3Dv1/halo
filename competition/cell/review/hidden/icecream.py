import pytest
from icecream import IceCreamDebugger
def test_scoped():
    a,b=IceCreamDebugger(),IceCreamDebugger()
    seen=[]; a.configureOutput(outputFunction=seen.append)
    with pytest.raises(LookupError):
        with a.disabled():
            with a.disabled(): assert a(3)==3
            assert not a.enabled and b.enabled
            raise LookupError()
    assert a.enabled and not seen
def test_initially_disabled():
    a=IceCreamDebugger(); a.disable()
    with a.disabled(): assert not a.enabled
    assert not a.enabled
