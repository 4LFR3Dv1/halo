import yaml
def test_nested():
    data={"a":None,"b":[None,{"n":None,"f":False,"z":0,"s":""}]}
    assert yaml.safe_load(yaml.safe_dump(data,omit_none_values=True))=={"b":[None,{"f":False,"z":0,"s":""}]}
    assert "a" in data and yaml.safe_load(yaml.safe_dump(data))==data
def test_stream():
    docs=[{"missing":None},[None],None]
    assert list(yaml.safe_load_all(yaml.safe_dump_all(iter(docs),omit_none_values=True)))==[{},[None],None]
