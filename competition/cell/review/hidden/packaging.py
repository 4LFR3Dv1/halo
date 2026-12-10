import pytest
from packaging.utils import canonicalize_version as cv
from packaging.version import Version
def test_release():
    assert cv(Version("2!3.0.0.0rc2+X"),min_release_segments=2)=="2!3.0rc2+x"
    assert cv("1",min_release_segments=3)=="1"
    assert cv("1.2.0.0",min_release_segments=2)=="1.2"
def test_modes():
    assert cv("1.0.0",min_release_segments=1,strip_trailing_zero=False)=="1.0.0"
    assert cv("junk")=="junk" and cv("1.0")=="1"
    with pytest.raises(ValueError): cv("1",min_release_segments=0)
