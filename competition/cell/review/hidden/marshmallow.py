import pytest
from marshmallow import ValidationError,validate
def test_unhashable():
    v=validate.ContainsOnly([[1],[2]],unique=True,error="invalid combination")
    assert v([[2],[1]])==[[2],[1]]
    with pytest.raises(ValidationError,match="invalid combination"): v([[1],[1]])
    with pytest.raises(ValidationError): v([[3]])
def test_legacy():
    assert validate.ContainsOnly(["x"])(["x","x"])==["x","x"]
    assert validate.ContainsOnly([],unique=True)([])==[]
