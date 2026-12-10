import gc
from blinker import Signal, ANY


def test_scopes_and_send():
    s, sender = Signal(), object()
    def both(sender): pass
    def any_only(sender): pass
    def specific(sender): pass
    for fn in (both, any_only): s.connect(fn)
    for fn in (both, specific): s.connect(fn, sender)
    assert set(s.receivers_for(sender, include_any=False)) == {both, specific}
    assert len(list(s.receivers_for(sender, include_any=False))) == 2
    assert list(s.receivers_for(object(), include_any=False)) == []
    assert list(s.receivers_for(ANY, include_any=False)) == []
    assert set(s.receivers_for(ANY)) == {both, any_only}
    assert {fn for fn, _ in s.send(sender)} == {both, specific, any_only}


def test_dead():
    s, sender = Signal(), object()
    def fn(sender): pass
    s.connect(fn, sender)
    del fn
    gc.collect()
    assert list(s.receivers_for(sender, include_any=False)) == []
