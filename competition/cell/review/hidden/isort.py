import isort
def test_missing():
    assert isort.code("import z\nimport a",preserve_final_newline=True)=="import a\nimport z"
    assert isort.code("import z\nimport a")=="import a\nimport z\n"
def test_crlf():
    assert isort.code("import z\r\nimport a\r\n",preserve_final_newline=True)=="import a\r\nimport z\r\n"
    assert isort.code("",preserve_final_newline=True)==""
