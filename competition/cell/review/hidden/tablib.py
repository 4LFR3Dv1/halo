import tablib
def test_blanks():
    data='discard\n\nkey,val\n1,"a\nb"\n\n,\n'
    t=tablib.Dataset().load(data,format='csv',skip_lines=1,skip_blank_records=True)
    assert t.headers==['key','val'] and list(t)==[('1','a\nb'),('','')]
def test_headerless():
    t=tablib.Dataset().load('\nx,y\n\na,b\n',format='csv',headers=False,skip_blank_records=True)
    assert t.headers is None and list(t)==[('x','y'),('a','b')]
    assert tablib.Dataset().load('h\nv\n',format='csv').headers==['h']
