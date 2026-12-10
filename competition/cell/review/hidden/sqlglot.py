import sqlglot
def test_multiple():
    sql="select 'a;b';select 2;"
    default=sqlglot.transpile(sql)
    assert default==["SELECT 'a;b'","SELECT 2"]
    assert sqlglot.transpile(sql,terminate=True)==[s+";" for s in default]
def test_explicit_false():
    assert sqlglot.transpile("select 7;",terminate=False)==["SELECT 7"]
