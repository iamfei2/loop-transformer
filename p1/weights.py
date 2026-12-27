"""Download the pinned Llama distill checkpoint into this project's inputs only."""
from pathlib import Path
import requests,concurrent.futures,hashlib,time,json
from restore_weights import digest
MODEL='DeepSeek-R1-Distill-Llama-8B'
REV='6a6f4aa4197940add57724a7707d069478df56b1'
ROOT=Path('inputs')/MODEL
def large(tmp,url,size):
    from shutil import copyfileobj
    chunk=64*1024**2
    def part(i):
        start=i*chunk;end=min(start+chunk,size)-1
        path=tmp.with_name(tmp.name+str(i))
        if path.exists() and path.stat().st_size==end-start+1:return path
        if tmp.exists() and tmp.stat().st_size>end:
            with tmp.open('rb') as f:f.seek(start);path.write_bytes(f.read(end-start+1))
            return path
        for n in range(10):
            try:
                with requests.get(url+('' if n%2==0 else '?download=true'),headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,120)) as r:
                    assert r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{size}',r.status_code
                    with path.open('wb') as f:
                        for data in r.iter_content(1024**2):f.write(data)
                assert path.stat().st_size==end-start+1
                print(tmp.name,i,'ok',flush=True)
                return path
            except Exception as e:
                print(i,type(e).__name__,str(e)[:30],flush=True);time.sleep(5+n)
        raise RuntimeError((tmp,i))
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        paths=list(pool.map(part,range((size+chunk-1)//chunk)))
    with tmp.open('wb') as out:
        for path in paths:
            with path.open('rb') as inp:copyfileobj(inp,out,1024**2)
    return paths
def fetch(x):
    name=x['rfilename']
    assert Path(name).name==name
    dst=ROOT/name
    assert dst.resolve()==Path.cwd()/dst
    url=f'https://huggingface.co/deepseek-ai/{MODEL}/resolve/{REV}/{name}'
    if not dst.exists():
        tmp=dst.with_suffix(dst.suffix+'.part')
        parts=large(tmp,url,x["size"]) if "lfs" in x else []
        for i in range(6):
            try:
                pos=tmp.stat().st_size if tmp.exists() else 0
                if pos==x['size']:break
                with requests.get(url+('' if i%2==0 else '?download=true'),stream=True,timeout=(20,90),headers={'Range':f'bytes={pos}-'} if pos else {}) as r:
                    if r.status_code not in (200,206):raise IOError(r.status_code)
                    if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {pos}-')
                    with tmp.open('ab' if r.status_code==206 else 'wb') as f:
                        for data in r.iter_content(2**20):f.write(data)
                if tmp.stat().st_size==x['size']:break
            except Exception as e:print(name,type(e).__name__,str(e)[:45],flush=True);time.sleep(3)
        assert tmp.stat().st_size==x['size']
        actual=digest(tmp)
        if 'lfs' in x:assert actual==x['lfs']['sha256']
        else:assert hashlib.sha1(f"blob {x['size']}\0".encode()+tmp.read_bytes()).hexdigest()==x['blobId']
        tmp.rename(dst)
        for path in parts:path.unlink()
    else:
        actual=digest(dst)
        if 'lfs' in x:assert actual==x['lfs']['sha256']
        else:assert hashlib.sha1(f"blob {x['size']}\0".encode()+dst.read_bytes()).hexdigest()==x['blobId']
    print('verified',name,flush=True)
    return actual+'  '+str(dst)+'\n'
if __name__=='__main__':
    resp=requests.get(f'https://huggingface.co/api/models/deepseek-ai/{MODEL}/revision/{REV}?blobs=true',timeout=20)
    data=resp.json();assert data['sha']==REV
    files=[x for x in data['siblings'] if x['rfilename'].endswith(('.json','.safetensors')) or x['rfilename']=='LICENSE']
    assert len(files)==8
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        sums=''.join(pool.map(fetch,files))
    path=Path('runs/p1/llama.sha256')
    if path.exists():assert path.read_text()==sums
    else:path.write_text(sums)
