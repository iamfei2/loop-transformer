"""Pinned evaluation sources. No test download until the train gate and freeze."""
from pathlib import Path
from p0g.core import G,DATA,checksum
from p0g.check import check_hashes
import requests,concurrent.futures,time
SRC=[
 ('HuggingFaceH4/MATH-500','6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be','test.jsonl'),
 ('HuggingFaceH4/aime_2024','2fe88a2f1091d5048c0f36abc874fb997b3dd99a','data/train-00000-of-00001.parquet'),
 ('opencompass/AIME2025','a6ad95f611d72cf628a80b58bd0432ef6638f958','aime2025-I.jsonl'),
 ('opencompass/AIME2025','a6ad95f611d72cf628a80b58bd0432ef6638f958','aime2025-II.jsonl'),
 ('Hothan/OlympiadBench','91184b52131e7fc9455fef848035173aea8cc01a','OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet')]
ROOT=Path('.runtime/p0g/source')
def path(i):return ROOT/Path(SRC[i][-1]).name
def fetch(i):
    dest=path(i)
    assert dest.resolve()==Path.cwd()/dest
    repo,rev,f=SRC[i]
    if not dest.exists():
        for suf in ('','?download=true',''):
            try:
                r=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}'+suf,timeout=(10,60))
                r.raise_for_status()
                assert r.content.startswith(b'PAR1' if f.endswith('parquet') else b'{')
                tmp=dest.with_suffix('.part')
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                break
            except Exception as e:
                print(i,type(e).__name__,str(e)[:75],flush=True)
                time.sleep(2)
    assert dest.exists(),dest
    print(i,dest,checksum(dest),flush=True)
if __name__=='__main__':
    check_hashes(G/'dev.sha256');check_hashes(G/'frozen.sha256')
    assert (G/'gate.json').exists()
    ROOT.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(5) as t:list(t.map(fetch,range(len(SRC))))
