import attrs, pytest
@pytest.mark.parametrize("value,expected",[(b"YeS",True),(b"OFF",False),(b"0",False),(b"t",True),("f",False),(1,True)])
def test_conversion(value,expected):
    @attrs.define
    class Settings:
        flag=attrs.field(converter=attrs.converters.to_bool)
    assert Settings(value).flag is expected
@pytest.mark.parametrize("value",[b"\xff",b" yes",b""])
def test_invalid(value):
    with pytest.raises(ValueError): attrs.converters.to_bool(value)
