import pytest
from hyperlink import EncodedURL,DecodedURL
@pytest.mark.parametrize("cls",[EncodedURL,DecodedURL])
def test_single(cls):
    u=cls.from_text("https://example.org/?a=ok&bare&empty=&double=x&double=x")
    sentinel=object()
    assert u.getone("a")=="ok" and u.getone("missing",sentinel) is sentinel
    assert u.getone("bare",sentinel) is None and u.getone("empty",sentinel)==""
    with pytest.raises(ValueError): u.getone("double")
    assert u.get("double")==["x","x"]
