"""Inspect external archive metadata before selecting any external test images."""
from pathlib import Path
import urllib.request,json,struct
HERE=Path(__file__).resolve().parent
meta=json.loads((HERE/'external_figshare.json').read_text())
f=next(f for f in meta['files'] if f['name']=='HBID24K_Samples.zip')
req=urllib.request.Request(f['download_url'],headers={'Range':f'bytes={f["size"]-250000}-{f["size"]-1}'})
with urllib.request.urlopen(req,timeout=60) as r:
    data=r.read(250001);status=r.status;headers=dict(r.headers)
(HERE/'external_zip_probe.json').write_text(json.dumps(dict(status=status,headers=headers,bytes_read=len(data)),indent=2))
if status!=206:raise RuntimeError('Archive host ignores byte range, bounded probe stopped')
(HERE/'external_zip_tail.bin').write_bytes(data)
names=[];pos=0
while True:
    pos=data.find(b'PK\x01\x02',pos)
    if pos<0:break
    h=struct.unpack_from('<4s6H3I5H2I',data,pos)
    n,e,c=h[10:13];name=data[pos+46:pos+46+n].decode('utf8',errors='replace');names.append(dict(name=name,compressed=h[8],uncompressed=h[9],offset=h[-1]));pos+=46+n+e+c
(HERE/'external_zip_inventory.json').write_text(json.dumps(names,indent=2))
print('central entries',len(names),names[:8])
