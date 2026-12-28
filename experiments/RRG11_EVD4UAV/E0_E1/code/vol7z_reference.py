"""Read-only concatenated .7z volumes via libarchive, with a seekable virtual stream."""
import bisect, ctypes as C, ctypes.util, io, os, pathlib, struct, zlib
LIB=C.CDLL(ctypes.util.find_library("archive"))
def bind(name,restype,args):
    f=getattr(LIB,name);f.restype=restype;f.argtypes=args;return f
P=C.c_void_p; I=C.c_int; L=C.c_int64; S=C.c_ssize_t; N=C.c_size_t; B=C.c_char_p
READ=C.CFUNCTYPE(S,P,P,C.POINTER(P))
SKIP=C.CFUNCTYPE(L,P,P,L)
SEEK=C.CFUNCTYPE(L,P,P,L,I)
CLOSE=C.CFUNCTYPE(I,P,P)
new=bind("archive_read_new",P,[])
support=bind("archive_read_support_format_7zip",I,[P])
filter_all=bind("archive_read_support_filter_all",I,[P])
set_seek=bind("archive_read_set_seek_callback",I,[P,SEEK])
open2=bind("archive_read_open2",I,[P,P,P,READ,SKIP,CLOSE])
next_header=bind("archive_read_next_header",I,[P,C.POINTER(P)])
data=bind("archive_read_data",S,[P,P,N])
skip_data=bind("archive_read_data_skip",I,[P])
free=bind("archive_read_free",I,[P])
err=bind("archive_error_string",B,[P])
path_name=bind("archive_entry_pathname_utf8",B,[P])
size=bind("archive_entry_size",L,[P])
filetype=bind("archive_entry_filetype",I,[P])
link=bind("archive_entry_symlink",B,[P])
hardlink=bind("archive_entry_hardlink",B,[P])
enc=bind("archive_entry_is_encrypted",I,[P])
fmt=bind("archive_format_name",B,[P])
class Volumes:
    def __init__(self,paths,base=0,length=None):
        self.paths=paths;self.fs=[p.open("rb") for p in paths];self.starts=[0]
        for p in paths:self.starts.append(self.starts[-1]+p.stat().st_size)
        self.pos=0;self.base=base;self.total=self.starts[-1]-base if length is None else length
        if base<0 or self.total<0 or base+self.total>self.starts[-1]:raise ValueError("invalid stream range")
    def read(self,n):
        if self.pos==self.total:return b""
        if self.pos<0 or self.pos>self.total:raise ValueError("stream position")
        absolute=self.pos+self.base
        i=bisect.bisect_right(self.starts,absolute)-1;f=self.fs[i];offset=absolute-self.starts[i]
        f.seek(offset);d=f.read(min(n,self.starts[i+1]-absolute,self.total-self.pos))
        if not d:raise IOError("unexpected end of volume")
        self.pos+=len(d);return d
    def seek(self,off,whence=0):
        newpos=off if whence==0 else self.pos+off if whence==1 else self.total+off if whence==2 else -1
        if not 0<=newpos<=self.total:raise ValueError("seek out of range")
        self.pos=newpos;return newpos
    def read_n(self,n):
        chunks=[]
        while n:
            d=self.read(n)
            if not d:raise EOFError
            chunks.append(d);n-=len(d)
        return b"".join(chunks)
    def close(self):
        for f in self.fs:f.close()
def validate(paths):
    expected=[f"EVD4UAV.7z.{i:03d}" for i in range(1,len(paths)+1)]
    if not paths or [p.name for p in paths]!=expected:raise ValueError("noncontiguous volume filenames")
    sizes=[p.stat().st_size for p in paths]
    if len(set(sizes[:-1]))!=1 or not 0<sizes[-1]<=sizes[0]:raise ValueError("unexpected volume sizes")
    v=Volumes(paths)
    try:
        h=v.read_n(32)
        if h[:6]!=b"7z\xbc\xaf\x27\x1c":raise ValueError("wrong archive signature")
        crc,off,n,crc2=struct.unpack("<IQQI",h[8:])
        if zlib.crc32(h[12:])!=crc or 32+off+n!=v.total:raise ValueError("header CRC/total size mismatch")
        if n>16*1024*1024:raise ValueError("unexpectedly large next-header")
        v.seek(32+off);nh=v.read_n(n)
        if zlib.crc32(nh)!=crc2:raise ValueError("next header CRC mismatch")
        return {"volume_count":len(paths),"volume_sizes":sizes,"total_bytes":v.total,"start_header_crc_ok":True,"next_header_crc_ok":True,"expected_total_bytes":32+off+n,"version":list(h[6:8])}
    finally:v.close()
class Archive:
    def __init__(self,paths,base=0,length=None):
        self.stream=Volumes(paths,base,length);self.a=new();self.buf=C.create_string_buffer(4*1024*1024);self.callback_error=None
        def rd(a,x,out):
            try:
                d=self.stream.read(len(self.buf));C.memmove(self.buf,d,len(d));out[0]=C.addressof(self.buf);return len(d)
            except Exception as e:self.callback_error=e;return -1
        def sk(a,x,n):
            try:
                n=min(n,self.stream.total-self.stream.pos);self.stream.seek(n,1);return n
            except Exception as e:self.callback_error=e;return -1
        def se(a,x,n,whence):
            try:return self.stream.seek(n,whence)
            except Exception as e:self.callback_error=e;return -1
        def cl(a,x):return 0
        self.rd=READ(rd);self.sk=SKIP(sk);self.se=SEEK(se);self.cl=CLOSE(cl)
        try:
            self.check(support(self.a));self.check(filter_all(self.a));self.check(set_seek(self.a,self.se))
            self.check(open2(self.a,None,None,self.rd,self.sk,self.cl))
        except Exception:self.close();raise
    def check(self,n):
        if n<0:raise RuntimeError(f"libarchive({n}): {err(self.a)}; callback={self.callback_error}")
        return n
    def __iter__(self):
        e=P()
        while True:
            status=next_header(self.a,C.byref(e))
            if status==1:return
            self.check(status)
            raw=path_name(e)
            if raw is None:raise ValueError("Invalid path encoding")
            yield {"name":raw.decode("utf8"),"size":int(size(e)),"type":filetype(e),"link":bool(link(e) or hardlink(e)),"encrypted":enc(e)}
    def contents(self,chunk=1024*1024):
        b=C.create_string_buffer(chunk)
        while True:
            n=data(self.a,b,chunk);self.check(n)
            if n==0:break
            yield b.raw[:n]
    def skip(self): self.check(skip_data(self.a))
    def close(self):
        if self.a:free(self.a);self.a=None
        self.stream.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
