import io

import pytest
from urllib3.exceptions import ReadTimeoutError,ProtocolError

from geofusion.osv_range_zip import RangeFile


@pytest.mark.parametrize('failure',[ReadTimeoutError(None,'source','Read timed out'),ProtocolError('connection dropped')])
def test_raw_cdn_failure_retries_without_committing_partial_bytes(monkeypatch,failure):
    payload=b'0123456789';calls=[]
    class Broken:
        def read(self,n):raise failure
    class Response:
        status_code=206;headers={'Content-Range':'bytes 2-6/10'};url='https://cdn.example.test/signed'
        def __init__(self,broken):self.raw=Broken() if broken else io.BytesIO(payload[2:7])
        def __enter__(self):return self
        def __exit__(self,*args):return None
        def raise_for_status(self):pass
    class Session:
        def get(self,url,headers,**kwargs):calls.append((url,headers));return Response(len(calls)==1)
        def close(self):pass
    monkeypatch.setattr('geofusion.osv_range_zip.requests.Session',Session)
    monkeypatch.setattr('geofusion.osv_range_zip.time.sleep',lambda seconds:None)
    reader=RangeFile('https://source.example.test/pinned',len(payload));reader.direct='https://cdn.example.test/old'
    assert reader.fetch(2,7)==payload[2:7]
    assert len(calls)==2 and calls[1][0]=='https://source.example.test/pinned'
    assert len(reader.buffers)==1 and reader.buffers[0][2]==payload[2:7]
    assert reader.fetch(2,7)==payload[2:7] and len(calls)==2
    reader.close()


def test_persistent_raw_timeout_is_bounded_and_never_cached(monkeypatch):
    calls=[]
    class Session:
        def get(self,*args,**kwargs):
            calls.append(1);raise ReadTimeoutError(None,'source','permanent outage')
        def close(self):pass
    monkeypatch.setattr('geofusion.osv_range_zip.requests.Session',Session)
    monkeypatch.setattr('geofusion.osv_range_zip.time.sleep',lambda seconds:None)
    reader=RangeFile('https://source.example.test/pinned',10)
    with pytest.raises(ReadTimeoutError):reader.fetch(0,5)
    assert len(calls)==9 and reader.buffers==[]
    reader.close()
