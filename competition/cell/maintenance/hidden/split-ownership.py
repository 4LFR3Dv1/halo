import ast
from pathlib import Path
import more_itertools as mi
import pytest

@pytest.mark.parametrize(("mode","expected"), [
    ("left", ["|","a|","|","b|",""]), ("right", ["","|a","|","|b","|"]),
    (True, ["","|","a","|","","|","b","|",""]), (False, ["","a","","b",""])])
def test_edges_and_consecutive(mode, expected):
    assert ["".join(x) for x in mi.split_at("|a||b|", lambda c: c=="|", keep_separator=mode)] == expected

@pytest.mark.parametrize(("mode","expected"), [("right", ["a","|b|c"]), ("left", ["a|","b|c"])])
def test_bounded_predicate(mode, expected):
    seen=[]
    def check(c):
        seen.append(c)
        return c=="|"
    assert ["".join(x) for x in mi.split_at("a|b|c", check, 1, mode)] == expected
    assert seen == ["a", "|"]
    seen.clear()
    assert list(mi.split_at("||",check,0,mode)) == [["|","|"]]
    assert not seen

def test_stream_and_stub():
    def src():
        yield "a"
        yield "#"
        raise RuntimeError("too early")
    assert next(mi.split_at(src(), lambda c: c=="#",keep_separator="left")) == ["a","#"]
    assert list(mi.split_at([], bool, keep_separator="right")) == [[]]
    stub = ast.parse((Path(mi.__file__).parent/"more.pyi").read_text())
    funcs=[n for n in stub.body if getattr(n,"name",None)=="split_at"]
    assert all(word in " ".join(ast.unparse(n) for n in funcs) for word in ("left","right"))
