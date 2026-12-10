import mistune
def test_interleaved():
    for flag in (True,False,True):
        s=mistune.markdown("a\nb",hard_wrap=flag)
        assert ("<br" in s)==flag
    assert "<br" not in mistune.markdown("a\nb")
def test_ast():
    for flag in (False, True):
        assert mistune.markdown("a\nb",True,"ast",None,hard_wrap=flag)==mistune.create_markdown(renderer="ast",hard_wrap=flag)("a\nb")
