"""Read-only public archive audit. Standard library plus NumPy, no project imports.

This auxiliary analysis never runs on the serving path. Only the uniform deadline
metric and the tests specified in PLAN.md determine the confirmatory outcome.
"""
from collections import defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import math
import numpy as np

ROOT = Path('runs/p2b4')
SCHEDULES = ('uniform', 'early', 'late', 'discrete', 'end')
CONTRASTS = {
    'rank-grid': ('rank', 'grid'),
    'joint_rank-select': ('same_rank', 'same_select'),
    'joint_rank-grid': ('same_rank', 'same_grid'),
    'joint_rank-lite': ('same_rank', 'same_lite'),
    'joint_rank-pair': ('same_rank', 'same_pair'),
    'repeat-grid': ('repeat', 'grid'),
    'rank-select': ('rank', 'select'),
    'rank-lite': ('rank', 'lite'),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def integrate(events, position):
    """Sum jumps in correctness multiplied by the probability of a later cutoff."""
    last = 0
    previous_time = 0
    changes = []
    for j, event in enumerate(events):
        time = event['t']
        loc = event['d'][position]
        check(0 <= previous_time <= time <= 128 and -1 <= loc <= j, 'clock or future pointer')
        previous_time = time
        if loc == -1:
            continue
        now = events[loc]['y']
        check(now in (0, 1), 'nonbinary score')
        if now != last:
            u = time / 128
            weights = (1 - u, (1 - u)**2, 1 - u**2,
                       sum(time <= cut for cut in (32, 64, 96, 128)) / 4, 1)
            changes.append([(now - last) * x for x in weights])
        last = now
    values = [math.fsum(v) for v in zip(*changes)] if changes else [0.] * 5
    check(min(values) >= -1e-12 and max(values) <= 1 + 1e-12, 'area bounds')
    check(abs(values[0] * 2 - values[1] - values[2]) < 1e-12, 'cutoff identity')
    return values


def exposure(events):
    """Partition signed Rank minus Grid time by the last effective snapshot.

    A hold leaves the answer unchanged, a restoration selects a different
    earlier candidate. A malformed proposal changes neither policy. Both
    policies accept every natural publication, which ends any difference.
    """
    last = None
    result = defaultdict(float)
    usable = [j for j, ev in enumerate(events) if ev['v'] >= 0 or ev['i'] < 0]
    for p, j in enumerate(usable):
        ev = events[j]
        if ev['i'] < 0:
            check(ev['d'][0] == ev['d'][3] == j, 'natural precedence')
            break
        check(ev['d'][0] == j, 'Grid skipped a valid snapshot')
        loc = ev['d'][3]
        if loc != -1:
            check(0 <= loc <= j and events[loc]['v'] >= 0, 'missing historical candidate')
            last = loc
        check(last is not None, 'missing first answer')
        if last == j:
            continue
        stop = events[usable[p+1]]['t'] if p+1 < len(usable) else 128
        dt = stop - ev['t']
        check(dt >= 0, 'negative exposure')
        delta = events[last]['y'] - ev['y']
        if delta:
            key = ('inside' if ev['in'] else 'outside') + ('_hold' if loc == -1 else '_restore')
            result[key + ('_saved' if delta > 0 else '_lost')] += dt
    return result


def intervals(values, weights):
    """Direct indexing rather than multiplicities or a matrix product."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    check(len(values) == len(weights) and min(weights) > 0, 'bootstrap units')
    rng = np.random.default_rng(735428)
    draws = []
    totals = values * weights[:, None]
    for _ in range(100):
        indices = rng.integers(len(values), size=(100, len(values)))
        draws.append(totals[indices].sum(1) / weights[indices].sum(1)[:, None])
    return np.quantile(np.concatenate(draws), [.00625, .99375], axis=0).T


def grouped_intervals(ids, by_id, cohort):
    units = [np.mean([by_id[k][s] for s in range(3)], axis=0) for k in ids]
    batches = defaultdict(list)
    for k, x in zip(ids, units, strict=True):
        batches[cohort[k]].append(x)
    return dict(by_question=intervals(units, np.ones(len(ids))),
                by_batch=intervals([np.mean(z, axis=0) for z in batches.values()],
                                   [len(z) for z in batches.values()]))


def paired_endpoint(a, b):
    wins = sum(x > y for x, y in zip(a, b, strict=True))
    losses = sum(x < y for x, y in zip(a, b, strict=True))
    n = wins + losses
    two_sided = min(1., sum(math.comb(n, k) for k in range(min(wins, losses)+1))*2 / (1 << n))
    return wins, losses, two_sided


def audit(packs, published, order):
    n = len(order)
    check(n % 192 == 0 and len(packs) == 24, 'wrong panel')
    cohorts = {ref[0]: i % (n // 24) for i, ref in enumerate(order)}
    check(len(cohorts) == n, 'duplicated manifest ID')
    trajectories, by_id = defaultdict(dict), defaultdict(dict)
    kind, durations = {}, defaultdict(dict)
    for p in packs:
        w, die = p['seed'], p['die']
        check(8 <= die <= 15 and 0 <= w <= 2 and len(p['rows']) == n//8, 'pack')
        for j, row in enumerate(p['rows']):
            k = row['id']
            check(k in cohorts and row['cohort'] == cohorts[k] == 8*(j//24) + (die-8+3*w)%8, 'cohort')
            check(row['kind'] == kind.setdefault(k, row['kind']), 'label class changed')
            check(w == row['seed'] and w not in trajectories[k], 'duplicate/seed mismatch')
            arms = row['arms']
            vals = {a: integrate(arms[a]['events'], 0) for a in ('grid','repeat','select','lite','rank')}
            stream = arms['joint']['events']
            for i, a in enumerate(('grid', 'select', 'lite', 'rank', 'pair')):
                vals['same_' + a] = integrate(stream, i)
            trajectories[k][w] = vals
            durations[k][w] = exposure(stream)
            by_id[k][w] = [100*(vals[a][0] - vals[b][0]) for a,b in CONTRASTS.values()]
    check(set(trajectories) == set(cohorts), 'question mismatch')
    check(all(set(rec) == {0,1,2} for rec in trajectories.values()), 'missing seed')
    result = {}
    for tag in ('all', 'int', 'frac'):
        ids = sorted(k for k in kind if tag in ('all', kind[k]))
        check(len(ids) == (n if tag == 'all' else n//2), 'panel size')
        size = len(ids)*3
        ci = grouped_intervals(ids, by_id, cohorts)
        panel = published['panels'][tag]
        check(panel['runs'] == size, 'size')
        gated = published['gates'].get(tag, {})
        compare = {}
        for col,(name,(a,b)) in enumerate(CONTRASTS.items()):
            expected = panel['effects'][name]
            x = np.array([[trajectories[k][w][a] for k in ids] for w in range(3)])
            y = np.array([[trajectories[k][w][b] for k in ids] for w in range(3)])
            delta = (x-y)*100
            check(abs(delta[:,:,0].mean() - expected['pp']) < 1e-9, name + ' mean')
            check(np.max(abs(delta[:,:,0].mean(1) - expected['seed_pp'])) < 1e-9, name + ' seeds')
            for level, z in ci.items():
                check(np.max(abs(z[col] - expected[level]['ci9875'])) < 1e-8, name + ' CI ' + level)
            if name in gated:
                check(all(z[col,0] > 0 for z in ci.values()) == gated[name], 'gate ' + name)
            key = a + '-' + b
            if key in panel['terminal']:
                for w in range(3):
                    win, loss, p = paired_endpoint(x[w,:,-1], y[w,:,-1])
                    ref = panel['terminal'][key][w]
                    check((win,loss) == (ref['win'],ref['loss']) and abs(p-ref['exact_p']) < 1e-10, 'endpoint')
            compare[name] = dict(zip(SCHEDULES, (round(float(d), 9) for d in delta.mean((0,1))), strict=True))
        by_cause = defaultdict(float)
        for k in ids:
            for w in range(3):
                for q, seconds in durations[k][w].items():
                    by_cause[q] += seconds * 100 / (128*size)
        gain = sum(v if k.endswith('_saved') else -v for k,v in by_cause.items())
        check(abs(gain-compare['joint_rank-grid']['uniform']) < 1e-8, 'signed seconds')
        result[tag] = dict(delta_pp=compare, joint_rank_grid_exposure_pp={k:round(v,9) for k,v in sorted(by_cause.items())})
    return result


def main():
    for name in ('frozen', 'confirm'):
        for line in (ROOT/(name+'.sha256')).read_text(encoding='utf-8').splitlines():
            digest, path = line.split('  ', 1)
            p = Path(path)
            check(not p.is_absolute() and '..' not in p.parts and p.resolve() == Path.cwd()/p, 'unexpected path')
            check(hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'checksum ' + path)
    summary = json.loads((ROOT/'confirm.json').read_text(encoding='utf-8'))
    refs = json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))['splits']['confirm']['order']
    check(len(refs) == 1920, 'unexpected manifest')
    output = {}
    for s in ('e2e', 'r1'):
        with gzip.open(ROOT/f'confirm-{s}.json.gz', 'rt', encoding='utf-8') as f:
            output[s] = audit(json.load(f)['packs'], summary['models'][s]['results'], refs)
    passes = {}
    for tag, names in [('all', ['rank-grid','joint_rank-select']), ('frac',['rank-grid','joint_rank-grid'])]:
        gates = [summary['models'][s]['results']['gates'][tag] for s in output]
        check(all(set(g) == set(names) for g in gates), 'unexpected tests')
        passes[tag] = all(g[name] for g in gates for name in names)
    check(summary['primary_pass'] == passes['all'], 'primary verdict')
    check(summary['noninteger_pass'] == all(passes.values()), 'secondary verdict')
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
