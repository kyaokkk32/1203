import json,urllib.request,struct,zlib
from pathlib import Path
H=Path(__file__).resolve().parent
files=json.loads((H/'external_zip_inventory.json').read_text())
u='https://ndownloader.figshare.com/files/57974164'
out=H/'external_probe';out.mkdir(exist_ok=True)
for f in [f for f in files if f['name'].endswith('.json')][:3]:
    start=f['offset'];end=start+f['compressed']+2048
    req=urllib.request.Request(u,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req,timeout=30) as r:
        assert r.status==206
        raw=r.read(end-start+1)
    head=struct.unpack_from('<4s5H3I2H',raw);n,e=head[-2:];pos=30+n+e;content=raw[pos:pos+f['compressed']]
    if head[3]==8:content=zlib.decompress(content,-15)
    dest=out/Path(f['name']).name;dest.write_bytes(content)
    d=json.loads(content);print(dest.name,list(d),str({k:v for k,v in d.items() if k!='imageData'})[:1200])
