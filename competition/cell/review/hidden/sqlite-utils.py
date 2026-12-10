import pytest
from sqlite_utils import Database
def table():
    t=Database(memory=True)["r"]; t.insert_all([{"id":i} for i in range(10)]); return t
def test_filtered():
    t=table()
    pages=list(t.rows_pages(2,where="id >= ?",where_args=[3],order_by="id desc",offset=1,limit=3))
    assert [[r["id"] for r in p] for p in pages]==[[8,7],[6]]
def test_boundaries():
    t=table()
    assert list(t.rows_pages(3,limit=0))==[]
    assert [len(p) for p in t.rows_pages(5)]==[5,5]
    with pytest.raises(ValueError): list(t.rows_pages(0))
