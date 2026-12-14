"""NumPy-only integrity checks on the public 2-D rectangular-cylinder histories.
Verifies reported signal statistics and clocks. Does not certify physical accuracy.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def table(name):
    with (ROOT / 'data' / (name + '.csv')).open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read():
    base = ROOT / 'traces'
    manifest = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))
    arrays = {}
    require({p.stem for p in base.glob('*.csv')} == set(manifest), 'trace inventory')
    for name, spec in manifest.items():
        path = base / (name + '.csv')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == spec['sha256'], name)
        x = np.genfromtxt(path, delimiter=',', names=True)
        require(all(np.isfinite(x[k]).all() for k in x.dtype.names), name)
        n, t0 = ((2200, 300) if name.startswith('holdout_') else
                 (1650, 80) if name.startswith('fork_') else (3000, 0))
        require(spec['rows'] == len(x) == n and spec['backend'] == 'cpu', name)
        c = spec['case']
        require(c['Re'] == 1000 and c['nz'] == 1 and c['model'] == 'rr3', name)
        np.testing.assert_allclose(x['t'], t0 + (np.arange(n) + 1) / 10, atol=1e-10, rtol=0)
        np.testing.assert_allclose(x['t_me'], x['t'] - .05, atol=1e-10, rtol=0)
        np.testing.assert_allclose(x['step'] * spec['step_dt'], x['t'], atol=1e-10, rtol=0)
        np.testing.assert_allclose(x['U'][x['t'] > 8], 1, rtol=0, atol=2.e-7)
        arrays[name] = x
    return arrays


def peak(x):
    # The eightfold padding interpolates peak locations, not record length.
    n = 8 * len(x)
    ps = np.abs(np.fft.rfft(np.hanning(len(x)) * (x - np.mean(x)), n=n))**2
    f = np.fft.rfftfreq(n, d=.1)
    k = np.where((ps[1:-1] >= ps[:-2]) & (ps[1:-1] > ps[2:]))[0] + 1
    k = k[(f[k] >= .04) & (f[k] <= .30)]
    require(k.size, 'missing local peak')
    return f[k[ps[k].argmax()]]


def window(x, row):
    a, b = (float(row[k]) for k in (('left', 'right') if 'left' in row else ('start', 'end')))
    v = x[(x['t_me'] >= a) & (x['t_me'] < b)]
    w = x[(x['t'] >= a) & (x['t'] < b)]
    require(len(v) == len(w) == round((b - a) * 10), 'incomplete time axis')
    keys = ('CD', 'CDstd', 'CLmean', 'CLrms', 'CMmean', 'CMrms', 'St',
            'St_v' if 'St_v' in row else 'St_probe')
    values = [op(v[k]) for k in ('CD', 'CL', 'CM') for op in (np.mean, np.std)]
    values.extend([peak(v['CL']), peak(w['wake_v'])])
    np.testing.assert_allclose(values, [float(row[k]) for k in keys], atol=2e-10, rtol=1e-10)


def main():
    arrays = read()
    main_runs = {k for k in arrays if k.startswith('M')}
    require(len(arrays) == 14 and len(main_runs) == 10, 'run count')
    require({r['case'] for r in table('results')} == main_runs, 'incorrect inclusion')
    for r in table('status'):
        if r['state'] == 'guard':
            require(r['case'] not in main_runs, 'guarded run in results')
    for r in table('results') + table('windows'):
        window(arrays[r['case']], r)
    for r in table('extended_windows'):
        name = r['case']
        window(np.concatenate((arrays[name], arrays['holdout_' + name])), r)
    for r in table('paired_windows'):
        name = 'M' + str(int(float(r['level'])))
        x = arrays[name + '_closed']
        if r['treatment'] == 'switched':
            # Endpoint probe at t*=80 is shared. The first fork force is centered at 80.05.
            x = np.concatenate((x[799:800], arrays['fork_' + name + '_switched']))
        window(x, r)
    for r in table('window_envelope'):
        if r['metric'] != 'CD':
            continue
        name = r['case']
        x = np.r_[arrays[name]['CD'][800:], arrays['holdout_' + name]['CD']]
        values = np.lib.stride_tricks.sliding_window_view(x, 2200).mean(-1)
        np.testing.assert_allclose([values.min(), values.max()],
                                   [float(r['lowest']), float(r['highest'])], atol=2e-11, rtol=0)
    report = {k:len(table(k)) for k in ['results','windows','extended_windows','paired_windows']}
    print('Verified', len(arrays), 'force records and both 2,201-position drag envelopes.', report)
    print('Numerical diagnostic only. Grid independence remains unresolved.')


if __name__ == '__main__':
    main()
