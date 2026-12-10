import inflect,pytest
@pytest.mark.parametrize("words",[[],["one"],["one","two"],["one","two,too","three"]])
def test_iterator(words):
    e=inflect.engine()
    assert e.join(iter(words))==e.join(words)
    assert e.join((x for x in words),conj="or",final_sep="...")==e.join(words,conj="or",final_sep="...")
def test_legacy():
    assert inflect.engine().join(["a","b","c"])=="a, b, and c"
