import io,tomllib,tomli_w
def test_nested():
    d={"z":3,"b":2,"child":{"y":0,"a":1},"array":[3,2,1]}
    s=tomli_w.dumps(d,sort_keys=True)
    assert tomllib.loads(s)==d and s.index("b =")<s.index("z =") and s.index("a =")<s.index("y =")
    assert tomli_w.dumps(d).index("z =")<tomli_w.dumps(d).index("b =")
def test_stream():
    buf=io.BytesIO(); d={"b":0,"a":2}
    assert tomli_w.dump(d,buf,sort_keys=True) is None
    assert buf.getvalue().decode()==tomli_w.dumps(d,sort_keys=True) and buf.getvalue().startswith(b"a =")
