from tqdm import tqdm
def test_binary():
    f=tqdm.format_sizeof
    assert f(1024,"B",binary_prefix=True)=="1.00KiB"
    assert f(-1048576,"B",binary_prefix=True)=="-1.00MiB"
    assert f(1023,"B",binary_prefix=True)=="1023B"
def test_small_and_decimal():
    assert tqdm.format_sizeof(12,"B",binary_prefix=True)=="12.0B"
    assert tqdm.format_sizeof(1000,"B")=="1.00kB"
