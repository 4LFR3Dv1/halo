from io import StringIO
import pytest
from pyexcel_io import get_data
@pytest.mark.parametrize("streaming",[False,True])
def test_csv(streaming):
    def rows(**kw):
        d=get_data(StringIO("red\ngreen\nblue\n"),file_type="csv",streaming=streaming,**kw)
        assert len(d)==1
        return list(next(iter(d.values())))
    assert rows(max_rows_per_sheet=2)==[["red"],["green"]]
    assert rows(max_rows_per_sheet=0)==[]
    assert len(rows())==3
    with pytest.raises(ValueError): rows(max_rows_per_sheet=-1)
