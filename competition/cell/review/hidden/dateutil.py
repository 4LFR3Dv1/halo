from datetime import datetime,timedelta,timezone
from dateutil.utils import within_delta
def test_endpoints():
    a=datetime(2025,1,1); d=timedelta(seconds=30)
    for b in (a-d,a+d):
        assert within_delta(a,b,-d) and not within_delta(a,b,-d,inclusive=False)
    assert not within_delta(a,a,timedelta(),inclusive=False)
def test_zones():
    a=datetime(2025,1,1,tzinfo=timezone.utc); b=a.astimezone(timezone(timedelta(hours=5)))
    assert within_delta(a,b,timedelta(seconds=1),inclusive=False)
