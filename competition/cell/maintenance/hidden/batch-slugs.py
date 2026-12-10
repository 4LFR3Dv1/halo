import io
import subprocess
import sys
import pytest
from slugify.__main__ import main

def call(args, data):
    return subprocess.run([sys.executable, "-m", "slugify", *args],input=data,text=True,capture_output=True)

@pytest.mark.parametrize(("data","want"), [("",""),("\n","\n"),("A B\n\nC D","a_b\n\nc_d\n"),("Café\r\nTwo\n","cafe\ntwo\n")])
def test_lines(data,want):
    result=call(["--stdin-lines","--algorithm","modern","--separator","_"],data)
    assert result.returncode==0 and result.stdout==want

@pytest.mark.parametrize("args", [["--stdin-lines","--stdin"],["--stdin-lines","name"]])
def test_exclusion(args):
    assert call(args, "z").returncode==2

def test_streaming(monkeypatch,capsys):
    class Stream(io.StringIO):
        def read(self,*args): raise AssertionError("bulk read")
        def readlines(self,*args): raise AssertionError("bulk read")
        def __iter__(self):
            yield "ONE\n"
            assert capsys.readouterr().out=="one\n"
            yield "TWO"
    monkeypatch.setattr(sys,"stdin",Stream())
    main(["slugify","--stdin-lines"])
    assert capsys.readouterr().out=="two\n"
    assert call(["--stdin"],"one\ntwo").stdout=="one-two\n"
