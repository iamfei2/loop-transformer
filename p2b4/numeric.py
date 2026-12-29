"""Conservative scalar equality for the whole mixed panel. No evaluation of expressions."""
from fractions import Fraction
import re
from functools import lru_cache

@lru_cache(maxsize=2048)
def number(text):
    if not text or len(text)>160:return None
    s=text.strip().replace('−','-')
    if len(s)>1 and s[0]=='$' and s[-1]=='$':s=s[1:-1].strip()
    if s.startswith(r'\(') and s.endswith(r'\)'):s=s[2:-2].strip()
    s=re.sub(r'\\(?:dfrac|tfrac)\b',r'\\frac',s)
    s=re.sub(r'\\[,;! ]',' ',s).strip()
    if re.search(r'[0-9]\s+[0-9]',s) and not re.fullmatch(r'[-+]?\\frac\s*[0-9]\s+[0-9]',s):return None
    s=re.sub(r'\s+','',s)
    if re.fullmatch(r'[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',s):return str(Fraction(s))
    m=re.fullmatch(r'([-+]?[0-9]+)/([-+]?[0-9]+)',s)
    if m and int(m[2]):return str(Fraction(int(m[1]),int(m[2])))
    m=re.fullmatch(r'([-+]?)\\frac(?:\{([-+]?[0-9]+)\}|([0-9]))(?:\{([-+]?[0-9]+)\}|([0-9]))',s)
    if m and int(m[4] or m[5]):
        return str(Fraction(int(m[2] or m[3])*(-1 if m[1]=='-' else 1),int(m[4] or m[5])))
    return None
