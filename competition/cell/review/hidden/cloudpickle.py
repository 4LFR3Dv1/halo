import cloudpickle as cp,pytest
import fractions,decimal
def test_nested():
    with pytest.raises(LookupError):
        with cp.pickle_by_value(fractions):
            with cp.pickle_by_value(fractions): assert "fractions" in cp.list_registry_pickle_by_value()
            assert "fractions" in cp.list_registry_pickle_by_value()
            raise LookupError()
    assert "fractions" not in cp.list_registry_pickle_by_value()
def test_existing():
    cp.register_pickle_by_value(decimal)
    try:
        with cp.pickle_by_value(decimal): pass
        assert "decimal" in cp.list_registry_pickle_by_value()
    finally: cp.unregister_pickle_by_value(decimal)
