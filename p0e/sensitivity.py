"""Post-hoc ambiguity and degree-unit scoring diagnostics. Keep all original actions."""
import re
from p0e.core import *
from p0e.verify import boundary,integer,decode,cue,special
from p0d.report import pair

# Broad rule, independent of responses and labels. May flag single-target questions.
PLURAL=r'(?i)\b(?:find|determine|calculate|give)\b[^?.;]{1,120}?\band\s+(?:the\s+|(?:find|determine|calculate|give)\b|\$[a-z]\$)'
DEG=r'^\s*([+-]?[0-9]+)\s*(?:\^\s*(?:\\circ|\{\s*\\circ\s*\})|°)\s*$'
def deg(s):
    b=boundary(s)
    if b is None:return None
    hit=re.fullmatch(DEG,s[:b])
    if hit:return str(int(hit[1]))
    return None
def degree_only(rows):
    values={k:{**v} for k,v in rows.items() if v['eligible']}
    changes={c:{} for c in CELLS}
    for d in DIES:
        folder=E/str(d)
        init={k:v['tokens'] for i in (0,1) for k,v in get(folder/f'initial{i}.json')['rows'].items()}
        for c in CELLS:
            z=get(folder/(c+'.json'))
            for k,v in z['published'].items():
                row=values[k];x=row[c]
                if v['pred'] is not None:continue
                n=z['parts'].get('natural',{}).get('rows',{}).get(k)
                s=z['parts'].get('short',{}).get('rows',{}).get(k)
                y=None
                if n and z['natural_at']<=z['limit']:
                    part=decode(init[k]+n['tokens']).rpartition(r'\boxed')[2].lstrip()
                    if part.startswith('{'):y=deg(part[1:])
                if y is None and s and z['seconds']<=z['limit']:y=deg(s['text'])
                if y is not None:
                    changes[c][k]=y
                    row[c]=dict(x,pred=y,hit=int(y==row['y']))
    return values,changes

def summary(panel):
    return dict(n=len(panel),scores={c:sum(v[c]['hit'] for v in panel.values()) for c in CELLS},
                primary=pair(panel,'repeat-64','fifo-64'),
                full_vs_direct=pair(panel,'tail-64','direct-64'),
                full_vs_immediate=pair(panel,'tail-64','short'))
def study(rows):
    ids=[x['id'] for x in get(E/'questions.json') if re.search(PLURAL,x['q'])]
    degrows,changes=degree_only(rows)
    keep={k:v for k,v in rows.items() if v['eligible'] and k not in ids}
    both={k:v for k,v in degrows.items() if k not in ids}
    return dict(posthoc=True,pattern=PLURAL,degree_rule=DEG,flagged=ids,
        excluded_eligible=[k for k in ids if rows[k]['eligible']],exclude=summary(keep),
        degrees=summary(degrows),reclassified=changes,both=summary(both))
