from semver import Version
import pytest
def test_tag():
    assert str(Version.parse("v3.0.7-alpha+ci",allow_v_prefix=True))=="3.0.7-alpha+ci"
    assert str(Version.parse(b"v8", optional_minor_and_patch=True,allow_v_prefix=True))=="8.0.0"
@pytest.mark.parametrize("s",["vv1.2.3","V1.2.3"])
def test_invalid(s):
    with pytest.raises(ValueError): Version.parse(s,allow_v_prefix=True)
def test_default():
    with pytest.raises(ValueError): Version.parse("v1.2.3")
    assert Version.parse("1.2.3").patch==3
