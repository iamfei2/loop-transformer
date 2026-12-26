"""Optional retrieval for reproduction of the training partition only."""
from pathlib import Path
import hashlib
ROOT=Path('.runtime/p0d_data')
REV='1b05109f9e5c1ad06c0663519502416c30b300f8'
SRC='AI-MO/NuminaMath-1.5'
HASHES=['1e37cedcc5104c0d5a9afbf8b26328a59d7005cd37c2bd08352419f5f0e03214',
        'bc48fdddc1ab4e559727ad4f1f03b0263785c1c16b7964fb885fba07e18d6a39',
        '951aa899fe2a1b64f5b40c6636372d35b9db4f0b9c922e874d4bf357db64da66']
def file(i):return ROOT/f'train-{i:05d}-of-00003.parquet'
def download(i):
    import requests
    dest=file(i)
    assert dest.resolve()==Path.cwd()/dest
    if not dest.exists():
        url=f'https://huggingface.co/datasets/{SRC}/resolve/{REV}/data/{dest.name}'
        for end in ['','?download=true']:
            try:
                with requests.get(url+end,timeout=(10,45),stream=True) as r:
                    print(dest,r.status_code,flush=True)
                    if r.status_code!=200:continue
                    tmp=dest.with_suffix('.part')
                    with tmp.open('wb') as f:
                        for chunk in r.iter_content(2**20):f.write(chunk)
                    assert hashlib.sha256(tmp.read_bytes()).hexdigest()==HASHES[i]
                    tmp.rename(dest)
                    break
            except requests.RequestException as exc:print(type(exc).__name__)
    assert dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==HASHES[i]
    print('PASS',dest,dest.stat().st_size,flush=True)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as executor:list(executor.map(download,range(3)))
