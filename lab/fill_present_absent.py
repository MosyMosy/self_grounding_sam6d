"""Present/absent rows of tab:controls and the values cited in Sec. 4.6, read from
revision/results/rev3/summary.json (local datasets), revision/results/hb_results.md (HB server scores) and
revision/results/rev3/wrong_paired/delta4_summary.json (matched wrong-dataset Delta4). No hand-typed numbers.
Usage (repo root): python3 Code/lab/fill_present_absent.py
"""
import os
import json, re
RES = os.environ.get('PRISMA_RESULTS', 'results')
S = json.load(open(os.path.join(RES, 'rev3/summary.json')))
W = json.load(open(os.path.join(RES, 'rev3/wrong_paired/delta4_summary.json')))
hb = {}
for line in open(os.path.join(RES, 'hb_results.md')):
    m = re.match(r'\|\s*(Present|Absent|Pooled, ViT-L)\s*\|\s*\d+\s*\|\s*([\d.]+)\s*\|', line)
    if m: hb[m.group(1).lower()] = float(m.group(2))
FIVE = ['tless', 'tudl', 'itodd', 'hb', 'ycbv']
FOUR = ['tless', 'tudl', 'itodd', 'ycbv', 'delta4']

def ap(v, ds):
    return hb['pooled, vit-l' if v == 'full' else v] if ds == 'hb' else S['ap'][v][ds]['ap']

def sg(x): return f'${x:+.2f}$'

def ci(lo, hi): return f'[{sg(lo)}, {sg(hi)}]'

for v in ['full', 'present', 'absent']:
    print(v, ' '.join(f'{d}={ap(v, d):.1f}' for d in FIVE), 'Mean5=%.1f' % (sum(ap(v, d) for d in FIVE) / 5))
for k in ['present - full', 'absent - full', 'present - absent']:
    p = S['paired_diff'][k]
    print(k, '; '.join(f"{d} {sg(p[d]['diff'])} {ci(*p[d]['ci95'])}" for d in FOUR))
for k in ['wrong - full']:
    p = W['diff'][k]
    print(k, '; '.join(f"{d} {sg(p[d][0])} {ci(*p[d][1])}" for d in FOUR))

def row(v, label):
    cells = ['--' if d in ('lmo', 'icbin') else f'{ap(v, d):.1f}'
             for d in ['lmo', 'tless', 'tudl', 'icbin', 'itodd', 'hb', 'ycbv']]
    m5 = sum(ap(v, d) for d in FIVE) / 5
    p = S['paired_diff'][f'{v} - full']['delta4']
    return (f'\\rev{{{label}}} & ' + ' & '.join(f'\\rev{{{c}}}' for c in cells) + f' & \\rev{{{m5:.1f}}} & '
            f"\\rev{{\\makecell{{{sg(p['diff'])}\\\\{{{ci(*p['ci95'])}}}}}}} \\\\")

print(row('present', 'Present'))
print(row('absent', 'Absent'))
