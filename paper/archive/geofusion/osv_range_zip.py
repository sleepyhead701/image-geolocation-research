"""Read selected JPEG members from pinned public ZIPs with checked HTTP ranges."""
from __future__ import annotations

import io
import json
from pathlib import Path
import re
import time
import zipfile

import requests
from urllib3.exceptions import HTTPError as Urllib3HTTPError


class RangeFile(io.RawIOBase):
    def __init__(self,url,size):
        self.url,self.size,self.position=url,int(size),0
        self.session=requests.Session()
        self.direct=None
        self.buffers=[]

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        target=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=target<=self.size:raise ValueError('ZIP seek outside source')
        self.position=target
        return target

    def fetch(self,start,end):
        end=min(int(end),self.size)
        if end<=start:return b''
        if end-start>32*1024**2:raise ValueError('Unexpectedly large ZIP range request')
        for left,right,value in reversed(self.buffers):
            if left<=start and end<=right:return value[start-left:end-left]
        for attempt in range(9):
            address=self.direct or self.url
            try:
                with self.session.get(address,headers={'Range':f'bytes={start}-{end-1}'},
                                      stream=True,timeout=(30,120)) as response:
                    if response.status_code in (401,403) and self.direct:
                        self.direct=None;continue
                    if response.status_code==429:
                        time.sleep(min(float(response.headers.get('Retry-After','15')),60));continue
                    response.raise_for_status()
                    if response.status_code!=206:
                        raise ValueError('Source must honor HTTP ranges; refusing full ZIP body')
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if not match or tuple(map(int,match.groups()))!=(start,end-1,self.size):
                        if self.direct:
                            self.direct=None;continue
                        raise ValueError('ZIP Content-Range/length differs from pinned source')
                    value=response.raw.read(end-start+1)
                    if len(value)!=end-start:raise IOError('Truncated ZIP range')
                    self.direct=response.url
                self.buffers.append((start,end,value))
                if len(self.buffers)>3:self.buffers.pop(0)
                return value
            except (requests.RequestException,OSError,Urllib3HTTPError) as error:
                # response.raw.read raises urllib3 errors directly, outside
                # requests' exception wrapping. Retry incomplete transfers too.
                if attempt==8:raise
                print(json.dumps({'stage':'zip_range_retry','attempt':attempt+1,'maximum_attempts':9,
                                  'start':start,'end':end,'error_type':type(error).__name__}),flush=True)
                self.direct=None;time.sleep(min(2**attempt,30))
        raise RuntimeError('Could not read pinned ZIP range')

    def read(self,n=-1):
        end=self.size if n<0 else min(self.size,self.position+n)
        value=self.fetch(self.position,end)
        self.position=end
        return value

    def close(self):
        self.session.close();super().close()


class RemoteZip:
    def __init__(self,url,size):
        self.reader=RangeFile(url,size)
        self.archive=zipfile.ZipFile(self.reader)

    def selected(self,ids):
        found=[]
        for entry in self.archive.infolist():
            stem=Path(entry.filename).stem
            if not entry.is_dir() and stem in ids:
                if not stem.isdigit() or Path(entry.filename).suffix.lower() not in ('.jpg','.jpeg','.png'):
                    raise ValueError('Unexpected image member name')
                if entry.file_size>20*1024**2 or entry.flag_bits&1:
                    raise ValueError('Unsupported oversized/encrypted image')
                found.append((stem,entry))
        return found

    def read(self,entry):
        # One HTTP window normally covers local header, name and JPEG payload.
        # zipfile still validates the decompressed length and CRC32.
        self.reader.fetch(entry.header_offset,entry.header_offset+entry.compress_size+1024)
        return self.archive.read(entry)

    def close(self):
        self.archive.close();self.reader.close()
