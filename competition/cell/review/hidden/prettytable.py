import json
from prettytable import PrettyTable
def test_records():
    t=PrettyTable(["name","n"]); t.add_rows([["one",1],["é",2],["three",3]])
    s=t.get_json_string(layout="records",fields=["name"],start=1,end=2,ensure_ascii=False)
    assert json.loads(s)==[{"name":"é"}] and "é" in s
def test_empty_and_default():
    t=PrettyTable(["id"])
    assert json.loads(t.get_json_string(layout="records"))==[]
    t.add_row([7])
    assert json.loads(t.get_json_string())==[["id"],{"id":7}]
