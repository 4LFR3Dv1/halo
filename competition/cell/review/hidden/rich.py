from rich.text import Text
def test_remainder():
    t=Text("a::bc::d"); t.stylize("red",3,5)
    a,b=t.split("::",maxsplit=1)
    assert (a.plain,b.plain)==("a","bc::d")
    assert [(s.start,s.end) for s in b.spans]==[(0,2)]
def test_zero_and_trailing():
    t=Text("A/B/")
    assert [x.plain for x in t.split("/",include_separator=True,maxsplit=1)]==["A/","B/"]
    assert [x.plain for x in t.split("/",maxsplit=2,allow_blank=True)]==["A","B",""]
    assert t.split("/",maxsplit=0)[0] is not t and t.split("/",maxsplit=0)[0].plain==t.plain
