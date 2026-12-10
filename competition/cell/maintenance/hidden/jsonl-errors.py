import io
import json
import pytest
from boltons.jsonutils import JSONLIterator

@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_audit(binary, reverse):
    data = '1\n  {oops}  \n  \n2\n!'
    stream = io.BytesIO(data.encode()) if binary else io.StringIO(data)
    calls = []
    reader = JSONLIterator(stream, True, reverse, on_error=lambda ex, line: calls.append((ex, line)))
    assert not calls
    assert list(reader) == ([2, 1] if reverse else [1, 2])
    expected = ['  {oops}  ', '!'][::-1 if reverse else 1]
    assert [line for _, line in calls] == ([line.encode() for line in expected] if binary else expected)
    assert all(isinstance(ex, json.JSONDecodeError) for ex, _ in calls)

def test_original_exception_and_callback_exception():
    seen = []
    with pytest.raises(json.JSONDecodeError) as caught:
        next(JSONLIterator(io.StringIO('x'), on_error=lambda ex, line: seen.append(ex)))
    assert seen == [caught.value]
    def fail(*args):
        raise LookupError("consumer")
    with pytest.raises(LookupError):
        next(JSONLIterator(io.StringIO("x"), ignore_errors=True, on_error=fail))

def test_later_errors_stay_lazy():
    calls = []
    it = JSONLIterator(io.StringIO("1\r\n  broken \r\n2\n"), True, on_error=lambda ex, line: calls.append(line))
    assert next(it) == 1 and calls == []
    assert next(it) == 2 and calls == ["  broken "]
