#!/usr/bin/env python3
"""gpuprof - explain a tok/s number from what the GPU actually did (task gpuprof, opus-prof).

  gpuprof run [--out DIR] [--nvml-ms 50] [--launches] [--overhead] -- CMD ...   trace CMD, then analyze
  gpuprof analyze DIR [--peak-gbs 1792] [--bin-us 2] [--idle-frac 0.5] [--counters FILE] [--min-nodes 50]
  gpuprof diff DIR_A DIR_B [--group N] [--top 25]                                 per-node / per-gap attribution
  gpuprof counters [--out DIR] [--skip-steps 3] [--metrics ...] -- CMD ...       ncu per-graph-node hardware counters
  gpuprof prefill DIR                                                            per-chunk component table vs step
  gpuprof fingerprint ...                                                        see fingerprint.sh

All outputs are TSV/JSON in the trace directory; see README.md for every column. Pure stdlib Python.
"""
import argparse, bisect, collections, hashlib, json, math, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.environ.get('WS', os.path.abspath(os.path.join(HERE, '../../..')))
LIB = os.environ.get('GPUPROF_LIB', os.path.join(WS, '.build/gpuprof/libgpuprof.so'))
SYNC_APIS = ('cuStreamSynchronize', 'cuCtxSynchronize', 'cuEventSynchronize', 'cuMemcpyDtoH_v2')

# ---------------------------------------------------------------- kernel classes (names only, no bytes)
CLASSES = [
    ('proj', r'^f_linear_(seg|tc|wide|seg_wide)'), ('unembed', r'^f_linear_fp8'), ('proj', r'^f_linear'),
    ('router', r'route_quant|^k_router|^k_group|^group_wide|^quant_(mx|nv)'),
    ('moe_gemm', r'expert'), ('moe_other', r'swiglu|swq_|^e_combine|^k_quant_'),
    ('global_attn', r'^scan|^attn_group|^attn_prefill|^far_|^a_group|^a_combine|^attn_combine|^rel_bias|^k_rel_bias|^k_attn_(group|far)'),
    ('local_attn', r'^_split|^_merge|local'),
    ('small', r'_c8|ctrl|pre_attn|post_attn|post_moe|attn_res|rmsnorm|conv|blend|softcap'),
    ('io', r'argmax|embed|^memcpy|^memset|sample'),
]
_CLS = [(c, re.compile(p)) for c, p in CLASSES]


def klass(name):
    for c, p in _CLS:
        if p.search(name):
            return c
    return 'other'


def demangle(n):
    m = re.match(r'_Z(\d+)(\w+)', n)
    if m:
        k = int(m.group(1))
        return m.group(2)[:k]
    return n.split('(')[0].split('<')[0]


def pct(xs, p):
    if not xs:
        return float('nan')
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    f = math.floor(k)
    return s[f] if f == len(s) - 1 else s[f] + (s[f + 1] - s[f]) * (k - f)


def med(xs):
    return pct(xs, 50)

# ---------------------------------------------------------------- loading


def load_trace(d):
    recs = []
    with open(os.path.join(d, 'trace.tsv')) as f:
        next(f)
        for l in f:
            p = l.rstrip('\n').split('\t')
            if len(p) < 12:
                continue
            kind, st, s, e, grid, block, smem, gid, nid, corr, nbytes, name = p[:12]
            recs.append(dict(kind=kind, stream=int(st), s=int(s), e=int(e), grid=grid, block=int(block),
                             gid=int(gid), nid=int(nid), corr=int(corr), cbytes=int(nbytes),
                             name=demangle(name) if kind == 'K' else name))
    recs.sort(key=lambda r: (r['s'], r['e']))
    return recs


def load_host(d):
    out = []
    p = os.path.join(d, 'host.tsv')
    if not os.path.exists(p):
        return out
    with open(p) as f:
        next(f)
        for l in f:
            a = l.rstrip('\n').split('\t')
            if len(a) >= 4:
                out.append(dict(api=a[0], t0=int(a[1]), t1=int(a[2]), corr=int(a[3])))
    out.sort(key=lambda h: h['t1'])
    return out


def load_mem(d):
    """M lines: per-process device memory (MiB) about once a second"""
    M = collections.defaultdict(list)
    p = os.path.join(d, 'nvml.tsv')
    if os.path.exists(p):
        for l in open(p):
            a = l.rstrip('\n').split('\t')
            if a[0] == 'M' and len(a) == 5 and a[4].isdigit() and a[3] in ('G', 'C'):
                M[(int(a[2]), a[3])].append(int(a[4]))
    return M


def proc_name(pid):
    try:
        return open(f'/proc/{pid}/comm').read().strip()
    except OSError:
        return '?'


def load_nvml(d):
    G, P = [], []
    p = os.path.join(d, 'nvml.tsv')
    if not os.path.exists(p):
        return G, P
    for l in open(p, errors='replace'):
        a = l.rstrip('\n').split('\t')
        try:
            parse_nvml_line(a, G, P)
        except (ValueError, IndexError):
            pass      # a torn line
    return G, P


def parse_nvml_line(a, G, P):
    if True:
        if a[0] == 'G' and len(a) == 12:
            G.append(dict(tc=int(a[1]), unix_us=int(a[2]), util=int(a[3]), mutil=int(a[4]), sm=int(a[5]),
                          mem=int(a[6]), mw=int(a[7]), temp=int(a[8]), pstate=int(a[9]), reasons=int(a[10], 16),
                          used=int(a[11])))
        elif a[0] == 'P' and len(a) == 6:
            P.append(dict(tc=int(a[1]), pid=int(a[2]), ts_us=int(a[3]), sm=int(a[4]), mem=int(a[5])))


def load_meta(d):
    m = {}
    p = os.path.join(d, 'meta.txt')
    if os.path.exists(p):
        for l in open(p):
            a = l.rstrip('\n').split('\t')
            if len(a) == 2:
                m[a[0]] = a[1]
    return m


def load_manifest(d, path=None):
    """engine-emitted kernel->tensor manifest (INKLING_PROF_MANIFEST, or synth --manifest).
    Returns capture blocks: list of lists of entries {name, grid, bytes, tensors} in launch order."""
    p = path or os.path.join(d, 'manifest.tsv')
    if not os.path.exists(p):
        return []
    blocks, cur, cap_prev = [], [], None
    with open(p) as f:
        hdr = next(f).rstrip('\n').split('\t')
        for l in f:
            a = dict(zip(hdr, l.rstrip('\n').split('\t')))
            cap = a.get('cap', '1')
            if cap_prev is not None and cap != cap_prev and cur:
                blocks.append(cur); cur = []
            cap_prev = cap
            b = a.get('bytes_read', '')
            cur.append(dict(name=a['name'], grid=a.get('grid', ''), bytes=(float(b) if b not in ('', '?') else None),
                            tensors=a.get('tensors', ''), cap=cap))
    if cur:
        blocks.append(cur)
    return blocks


def load_counters(path):
    """counters.tsv from `gpuprof counters`: key -> metrics dict (key = name#ordinal within the profiled step)"""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path) as f:
        hdr = next(f).rstrip('\n').split('\t')
        for l in f:
            a = dict(zip(hdr, l.rstrip('\n').split('\t')))
            out[a['key']] = {k: float(v) for k, v in a.items() if k not in ('key', 'name') and v not in ('', 'n/a')}
    return out

# ---------------------------------------------------------------- steps


def split_steps(recs, host, min_nodes):
    """step = GPU records completed before one host sync (cuStreamSynchronize & co); segments with fewer than
    min_nodes records are folded into the next step (their time stays inside that step's wall)."""
    bounds = [h['t1'] for h in host if h['api'].startswith(SYNC_APIS)]
    if not bounds:   # no host records: fall back to idle gaps > 200 us
        segs, cur, hw = [], [], None
        for r in recs:
            if hw is not None and r['s'] - hw > 200_000:
                segs.append((None, cur)); cur = []; hw = None
            cur.append(r); hw = r['e'] if hw is None else max(hw, r['e'])
        if cur:
            segs.append((None, cur))
    else:
        bounds.sort()
        buckets = collections.defaultdict(list)
        for r in recs:
            i = bisect.bisect_left(bounds, r['e'])
            buckets[i].append(r)
        segs = [(bounds[i] if i < len(bounds) else None, buckets[i]) for i in sorted(buckets)]
    # a small segment after a step (the argmax / token copy behind its own synchronous call, a sampling kernel)
    # belongs to that step: it is appended and the step's end moves to its sync. Small segments before the first
    # step are folded into it.
    steps, pend, prev_b = [], [], None
    for b, rs in segs:
        if len(rs) >= min_nodes:
            steps.append(dict(sync=b, prev=prev_b, recs=sorted(pend + rs, key=lambda r: (r['s'], r['e']))))
            pend = []; prev_b = b
        elif steps:
            st = steps[-1]
            st['recs'] = sorted(st['recs'] + rs, key=lambda r: (r['s'], r['e']))
            if b is not None:
                st['sync'] = b; prev_b = b
        else:
            pend.extend(rs)
    return steps


def critical_path(rs):
    """net = how far each node advances the step's completion front; gaps = time with nothing running.
    sum(net) + sum(gap) == span. overlap = dur - net (hidden behind earlier nodes: PDL / concurrency)."""
    hw = None; holder = None
    for r in rs:
        d = r['e'] - r['s']
        if hw is None:
            r['gap'] = 0; r['net'] = d; r['ovl_with'] = None
            hw = r['e']; holder = r; continue
        r['gap'] = max(0, r['s'] - hw)
        r['net'] = max(0, r['e'] - max(hw, r['s']))
        r['ovl_with'] = holder['key'] if r['s'] < hw else None
        if r['e'] > hw:
            hw = r['e']; holder = r


def keyed(rs):
    cnt = collections.Counter()
    for r in rs:
        r['key'] = f"{r['name']}#{cnt[r['name']]}"
        cnt[r['name']] += 1


def signature(rs):
    return hashlib.sha1('\n'.join(r['name'] for r in rs).encode()).hexdigest()[:10]

# ---------------------------------------------------------------- interference


def nvml_clock_map(G):
    if not G:
        return None
    offs = sorted(g['tc'] - g['unix_us'] * 1000 for g in G)
    return offs[len(offs) // 2]


def tag_steps(steps, G, P, pid, period_ms, tol, host_by_corr=None, gap_ns=30_000, stretch_node_ns=20_000, stretch_step_ns=100_000):
    """clean / disturbed per step. Evidence: another process had nonzero SM util in an NVML sample interval that
    overlaps the step; SM or memory clock below the busy mode; host-late or GPU-stall gaps inside the span; kernels
    stretched > 20 us over their own p10 (sum > 100 us). `slow` = span > group p10 x (1 + tol)."""
    host_by_corr = host_by_corr or {}
    off = nvml_clock_map(G)
    # NVML per-process samples: each covers (previous sample of that pid, this sample]; about 1/6 s each
    o_iv = []
    if off is not None:
        byp = collections.defaultdict(list)
        for p in P:
            if p['pid'] != pid:
                byp[p['pid']].append(p)
        for q, ps in byp.items():
            ps.sort(key=lambda p: p['ts_us'])
            prev = None
            for p in ps:
                t1s = p['ts_us'] * 1000 + off
                t0s = prev if prev is not None else t1s - 200_000_000
                if p['sm'] > 0:
                    o_iv.append((t0s, t1s, q, p['sm']))
                prev = t1s
    o_iv.sort()
    g_t = [g['tc'] for g in G]
    # clocks under load: samples with >= 50 % GPU util (idle samples run at lower clocks by design)
    busy = [g for g in G if g['util'] >= 50] or G
    sm_mode = collections.Counter(g['sm'] for g in busy).most_common(1)[0][0] if busy else None
    mem_mode = collections.Counter(g['mem'] for g in busy).most_common(1)[0][0] if busy else None
    win = period_ms * 1e6
    for st in steps:
        t0, t1 = st['t0'], st['t1']
        why = []
        hit = {f"pid{q}:{u}%" for (a0, a1, q, u) in o_iv if a0 < t1 and a1 > t0}
        if hit:
            why.append('other:' + ','.join(sorted(hit)))
        if G:
            i = max(0, bisect.bisect_left(g_t, t0) - 1)
            j = bisect.bisect_right(g_t, t1)
            near = [g for g in G[i:j + 1] if g['util'] >= 50] or G[i:j + 1]
            sm = min(g['sm'] for g in near); mm = min(g['mem'] for g in near)
            st['sm_mhz'] = sm; st['mem_mhz'] = mm; st['power_w'] = max(g['mw'] for g in near) / 1000
            if sm < 0.97 * sm_mode:
                why.append(f'smclk:{sm}<{sm_mode}')
            if mm < mem_mode:
                why.append(f'memclk:{mm}<{mem_mode}')
        # gaps inside the GPU span: host late (the next graph segment / kernel was submitted after the gap began:
        # the CPU thread was descheduled or busy) or GPU-side (work was queued, nothing of ours ran: another context
        # had the GPU, or a clock / power transition)
        hl = gs = 0
        for r in st['recs']:
            if r['gap'] < gap_ns:
                continue
            api = host_by_corr.get(r['corr'])
            if api and api[1] > r['s'] - r['gap'] + 2000:
                hl += r['gap']
            else:
                gs += r['gap']
        st['host_late_ns'] = hl; st['gpu_stall_ns'] = gs
        if hl:
            why.append(f'hostlate:{hl / 1e3:.0f}us')
        if gs:
            why.append(f'gpustall:{gs / 1e3:.0f}us')
        st['evidence'] = why
        # coarse NVML evidence (other:) names who was active; it does not by itself mark a 5 ms step disturbed
        st['disturbed'] = any(not e.startswith('other:') for e in why)
    # kernels stretched beyond their own fast floor (p10 duration of that node over the group): time-slicing with
    # another context or a clock drop shows up here even when no gap opens
    durs = collections.defaultdict(list)
    for st in steps:
        for r in st['recs']:
            durs[r['key']].append(r['e'] - r['s'])
    floor = {k: pct(v, 10) for k, v in durs.items()}
    for st in steps:
        ex = [((r['e'] - r['s']) - floor[r['key']], r['key']) for r in st['recs']]
        big = [(x, k) for x, k in ex if x > stretch_node_ns]
        st['stretch_ns'] = sum(x for x, _ in big)
        if st['stretch_ns'] > stretch_step_ns:
            top = max(big)
            st['evidence'].append(f"stretch:{st['stretch_ns'] / 1e3:.0f}us({top[1]}+{top[0] / 1e3:.0f})")
            st['disturbed'] = True
    spans = [s['span'] for s in steps]
    m = pct(spans, 10)
    for st in steps:
        st['slow'] = st['span'] > m * (1 + tol)


def culprit(st, node_med):
    """where a slow step lost its time: the node / gap with the largest excess over its own median"""
    best = []
    for r in st['recs']:
        nm = node_med.get(r['key'])
        if not nm:
            continue
        ex = (r['e'] - r['s']) - nm[0]
        gx = r['gap'] - nm[1]
        best.append((ex, 'node', r['key']))
        best.append((gx, 'gap_before', r['key']))
    best.sort(reverse=True)
    return [(round(x / 1e3, 1), k, n) for x, k, n in best[:3]]

# ---------------------------------------------------------------- bytes per node


def attach_bytes(group, manifest, counters):
    """bytes read per node: measured (ncu counters, by key) > engine manifest (matched by name sequence) > none"""
    ref = group[0]['recs']
    names = [r['name'] for r in ref if r['kind'] == 'K']
    src = {}
    if counters:
        for r in ref:
            c = counters.get(r['key'])
            if c and 'dram_read_bytes' in c:
                src[r['key']] = (c['dram_read_bytes'], 'measured')
    if manifest:
        # match the graph's kernel-name sequence to the latest manifest capture block(s) with the same names
        flat = [e for b in manifest for e in b]
        fn = [e['name'] for e in flat]
        n = len(names)
        start = None
        for i in range(len(fn) - n, -1, -1) if n else []:
            if fn[i] == names[0] and fn[i:i + n] == names:
                start = i; break
        if start is not None:
            ks = [r for r in ref if r['kind'] == 'K']
            for r, e in zip(ks, flat[start:start + n]):
                r['tensors'] = e['tensors']
                if r['key'] not in src and e['bytes'] is not None:
                    src[r['key']] = (e['bytes'], 'manifest')
    for r in ref:
        if r['key'] not in src and r['kind'] in 'MS' and r['cbytes']:
            src[r['key']] = (float(r['cbytes']), 'copy')
    return src


def busrate(st, nbytes, bin_ns):
    t0 = st['t0']
    nb = int((st['t1'] - t0) // bin_ns) + 1
    rate = [0.0] * nb
    for r in st['recs']:
        b = nbytes.get(r['key'])
        if not b:
            continue
        s, e = r['s'] - t0, r['e'] - t0
        bps = b[0] / max(e - s, 1)
        for i in range(int(s // bin_ns), int(e // bin_ns) + 1):
            lo, hi = max(s, i * bin_ns), min(e, (i + 1) * bin_ns)
            if hi > lo:
                rate[i] += bps * (hi - lo)
    return [x / bin_ns for x in rate]   # bytes/ns == GB/s


def idle_windows(st, rate, thr, bin_ns, min_us):
    out, i = [], 0
    t0 = st['t0']
    while i < len(rate):
        if rate[i] < thr:
            j = i
            while j < len(rate) and rate[j] < thr:
                j += 1
            if (j - i) * bin_ns / 1e3 >= min_us:
                ws, we = t0 + i * bin_ns, t0 + j * bin_ns
                act = [r for r in st['recs'] if r['s'] < we and r['e'] > ws]
                out.append(dict(start_us=round((ws - t0) / 1e3, 2), len_us=round((j - i) * bin_ns / 1e3, 2),
                                mean_gbs=round(sum(rate[i:j]) / (j - i), 1),
                                running=' '.join(sorted({r['key'] for r in act})[:6]) or '(nothing)'))
            i = j
        else:
            i += 1
    return out

# ---------------------------------------------------------------- measured bus rate (CUPTI PM sampling)


def load_pm(d):
    """PM samples, shifted into the trace's clock by the sampler's cupti timestamp at start when the GPU timestamps
    are in another domain (the fine offset is fitted later)"""
    p = os.path.join(d, 'pm.tsv')
    if not os.path.exists(p):
        return None
    out = []
    t_c = None
    for l in open(p):
        if l.startswith('# cupti_ns_at_start='):
            t_c = int(l.split('=')[1])
        if l.startswith('#'):
            continue
        a = l.split('\t')
        if len(a) >= 4:
            out.append((int(a[0]), int(a[1]), float(a[2]), float(a[3])))
    out.sort()
    if out and t_c is not None and abs(out[len(out) // 2][0] - t_c) > 60_000_000_000:   # > 60 s apart: another clock domain
        sh = t_c - out[0][0]
        out = [(x0 + sh, x1 + sh, r, w) for x0, x1, r, w in out]
    return out or None


def pm_window(pm, starts, t0, t1):
    """DRAM read / write bytes measured in [t0, t1] (samples cut proportionally)"""
    i = max(0, bisect.bisect_left(starts, t0) - 1)
    rd = wr = 0.0
    while i < len(pm) and pm[i][0] < t1:
        s0, s1, r, w = pm[i]
        ov = max(0, min(s1, t1) - max(s0, t0))
        if ov > 0 and s1 > s0:
            rd += r * ov / (s1 - s0); wr += w * ov / (s1 - s0)
        i += 1
    return rd, wr


def pm_compare(pm, grp, rep, rate, bin_ns, rep_bytes=None):
    """measured bytes per step (median over clean steps), the clock offset between PM samples and kernel records
    that best aligns the measured read rate with the derived one, and the measured series of the representative step"""
    starts = [x[0] for x in pm]
    if pm[-1][1] < grp[0]['t0'] or pm[0][0] > grp[-1]['t1']:
        return dict(note='PM samples do not overlap the steps (different clock domain?)')
    best = (None, 0)
    if not (pm[0][0] <= rep['t0'] and rep['t1'] <= pm[-1][1]):
        inside = [s for s in grp if pm[0][0] + 1_000_000 <= s['t0'] and s['t1'] <= pm[-1][1]]
        if inside:
            rep = sorted(inside, key=lambda s: s['span'])[len(inside) // 2]
            rate = busrate(rep, rep_bytes, bin_ns) if rep_bytes else rate
    if rate and any(rate):
        for off_us in range(-2000, 2001, 4):
            off = off_us * 1000
            m = [pm_window(pm, starts, rep['t0'] + i * bin_ns + off, rep['t0'] + (i + 1) * bin_ns + off)[0] / bin_ns
                 for i in range(len(rate))]
            mu_a = sum(rate) / len(rate); mu_b = sum(m) / len(m)
            cov = sum((x - mu_a) * (y - mu_b) for x, y in zip(rate, m))
            va = sum((x - mu_a) ** 2 for x in rate); vb = sum((y - mu_b) ** 2 for y in m)
            c = cov / math.sqrt(va * vb) if va > 0 and vb > 0 else 0
            if best[0] is None or c > best[1]:
                best = (off, c)
    off = best[0] or 0
    # only steps entirely inside the sampled interval (sampling may start late: --pm-delay)
    # the sampler's first sample spans its start-up (can be 100s of ms): coverage starts at the first regular sample
    first = next((i for i, x in enumerate(pm) if x[1] - x[0] < 100_000), 0)
    lo, hi = pm[first][0], pm[-1][1]
    cov = [s for s in grp if s['t0'] + off >= lo and s['t1'] + off <= hi]
    rds = [pm_window(pm, starts, s['t0'] + off, s['t1'] + off) for s in cov if not s['disturbed']] or \
          [pm_window(pm, starts, s['t0'] + off, s['t1'] + off) for s in cov] or [(0.0, 0.0)]
    series = [round(pm_window(pm, starts, rep['t0'] + i * bin_ns + off, rep['t0'] + (i + 1) * bin_ns + off)[0] / bin_ns, 1)
              for i in range(int((rep['t1'] - rep['t0']) // bin_ns) + 1)]
    return dict(read_bytes_per_step=med([r for r, _ in rds]), write_bytes_per_step=med([w for _, w in rds]),
                offset_ns=off, corr=round(best[1], 3), samples=len(pm), steps_covered=len(cov), series=series,
                derived=rate)

# ---------------------------------------------------------------- analyze


def analyze(d, a):
    recs = load_trace(d)
    host = load_host(d)
    G, P = load_nvml(d)
    meta = load_meta(d)
    pid = int(meta.get('pid', '0'))
    steps = split_steps(recs, host, a.min_nodes)
    host_by_corr = {h['corr']: (h['t0'], h['t1']) for h in host if h['api'].startswith(('cuGraphLaunch', 'cuLaunch', 'cuMemcpy'))}
    for st in steps:
        keyed(st['recs'])
        critical_path(st['recs'])
        st['t0'] = st['recs'][0]['s']; st['t1'] = max(r['e'] for r in st['recs'])
        st['span'] = st['t1'] - st['t0']
        st['wall'] = (st['sync'] - st['prev']) if st['sync'] and st['prev'] else None
        st['host_lead'] = (st['t0'] - st['prev']) if st['prev'] else None
        st['tail'] = (st['sync'] - st['t1']) if st['sync'] else None
        st['gaps'] = sum(r['gap'] for r in st['recs'])
        st['sig'] = signature(st['recs'])
        st['graph'] = any(r['gid'] for r in st['recs'])
    groups = collections.defaultdict(list)
    for st in steps:
        groups[st['sig']].append(st)
    order = sorted(groups.values(), key=lambda g: (-len(g), g[0]['t0']))
    order = [g for g in order if len(g) >= a.min_steps]
    manifest = load_manifest(d, getattr(a, 'manifest_from', None))
    pm = load_pm(d)
    counters = load_counters(a.counters or os.path.join(d, 'counters.tsv'))
    summary = dict(dir=d, records=len(recs), steps=len(steps), dropped=int(meta.get('dropped', '0')), groups=[])
    for gi, grp in enumerate(order):
        tag_steps(grp, G, P, pid, a.nvml_ms, a.slow_tol, host_by_corr, a.gap_us * 1000)
        # per-node medians over clean steps (all steps if none clean)
        base = [s for s in grp if not s['disturbed']] or grp
        per = collections.defaultdict(lambda: dict(dur=[], net=[], gap=[], ovl=collections.Counter()))
        for st in base:
            for r in st['recs']:
                p = per[r['key']]
                p['dur'].append(r['e'] - r['s']); p['net'].append(r['net']); p['gap'].append(r['gap'])
                if r['ovl_with']:
                    p['ovl'][r['ovl_with']] += 1
        node_med = {k: (med(v['dur']), med(v['gap'])) for k, v in per.items()}
        for st in grp:
            st['culprit'] = culprit(st, node_med) if st['slow'] else []
        nbytes = attach_bytes(grp, manifest, counters)
        ref = grp[0]['recs']
        gdir = os.path.join(d, f'g{gi}')
        os.makedirs(gdir, exist_ok=True)
        # nodes.tsv
        with open(os.path.join(gdir, 'nodes.tsv'), 'w') as f:
            f.write('idx\tkey\tclass\tgrid\tblock\tdur_us\tnet_us\tgap_before_us\toverlap_us\toverlaps\tbytes\tbytes_src\tgbs_dur\tgbs_net\ttensors\n')
            for i, r in enumerate(ref):
                p = per[r['key']]
                du, ne, ga = med(p['dur']) / 1e3, med(p['net']) / 1e3, med(p['gap']) / 1e3
                b = nbytes.get(r['key'])
                ov = p['ovl'].most_common(1)[0][0] if p['ovl'] else ''
                f.write(f"{i}\t{r['key']}\t{klass(r['name'])}\t{r['grid']}\t{r['block']}\t{du:.3f}\t{ne:.3f}\t{ga:.3f}\t"
                        f"{du - ne:.3f}\t{ov}\t{b[0] if b else ''}\t{b[1] if b else ''}\t"
                        f"{(b[0] / (du * 1e3) if b and du > 0 else 0):.1f}\t{(b[0] / (ne * 1e3) if b and ne > 0 else 0):.1f}\t"
                        f"{r.get('tensors', '')}\n")
        # classes
        cls = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])
        for r in ref:
            p = per[r['key']]; c = cls[klass(r['name'])]
            c[0] += med(p['dur']) / 1e6; c[1] += med(p['net']) / 1e6
            b = nbytes.get(r['key']); c[2] += b[0] if b else 0; c[3] += 1
        # steps.tsv
        with open(os.path.join(gdir, 'steps.tsv'), 'w') as f:
            f.write('step\tt0_ns\twall_ms\tspan_ms\thost_lead_ms\tsync_tail_ms\tgaps_ms\tsm_mhz\tmem_mhz\tpower_w\tstate\tslow\tevidence\tculprit\n')
            for i, st in enumerate(grp):
                f.write(f"{i}\t{st['t0']}\t{(st['wall'] or 0) / 1e6:.4f}\t{st['span'] / 1e6:.4f}\t{(st['host_lead'] or 0) / 1e6:.4f}\t"
                        f"{(st['tail'] or 0) / 1e6:.4f}\t{st['gaps'] / 1e6:.4f}\t{st.get('sm_mhz', '')}\t{st.get('mem_mhz', '')}\t"
                        f"{st.get('power_w', '')}\t{'disturbed' if st['disturbed'] else 'clean'}\t{int(st['slow'])}\t"
                        f"{';'.join(st['evidence'])}\t{st['culprit']}\n")
        # bus rate + idle windows on the median-span clean step
        rep = sorted(base, key=lambda s: s['span'])[len(base) // 2]
        rate = busrate(rep, nbytes, a.bin_us * 1000) if nbytes else []
        idle = idle_windows(rep, rate, a.idle_frac * a.peak_gbs, a.bin_us * 1000, a.min_idle_us) if rate else []
        pmres = pm_compare(pm, grp, rep, rate, a.bin_us * 1000, nbytes) if pm else None
        with open(os.path.join(gdir, 'busrate.tsv'), 'w') as f:
            f.write('t_us\tgbs\tmeasured_read_gbs\n')
            meas = pmres.get('series', []) if pmres else []
            if pmres and pmres.get('derived'):
                rate = pmres['derived']   # the representative step inside the sampled interval
            for i in range(max(len(rate), len(meas))):
                f.write(f"{i * a.bin_us}\t{rate[i] if i < len(rate) else 0:.1f}\t{meas[i] if i < len(meas) else ''}\n")
        with open(os.path.join(gdir, 'idle.tsv'), 'w') as f:
            f.write('start_us\tlen_us\tmean_gbs\trunning\n')
            for w in idle:
                f.write(f"{w['start_us']}\t{w['len_us']}\t{w['mean_gbs']}\t{w['running']}\n")
        walls = [s['wall'] / 1e6 for s in grp if s['wall']]
        cwalls = [s['wall'] / 1e6 for s in grp if s['wall'] and not s['disturbed']]
        spans = [s['span'] / 1e6 for s in grp]
        cspans = [s['span'] / 1e6 for s in grp if not s['disturbed']]
        slow = [s for s in grp if s['slow']]
        tb = sum(b[0] for b in nbytes.values())
        g = dict(group=gi, sig=grp[0]['sig'], steps=len(grp), nodes=len(ref), graph=grp[0]['graph'],
                 wall_ms=dict(median=med(walls), p10=pct(walls, 10), p90=pct(walls, 90)),
                 wall_clean_ms=dict(median=med(cwalls), p10=pct(cwalls, 10), n=len(cwalls)),
                 span_ms=dict(median=med(spans), p10=pct(spans, 10), p90=pct(spans, 90)),
                 span_clean_ms=dict(median=med(cspans), p10=pct(cspans, 10)),
                 host_lead_ms=med([s['host_lead'] / 1e6 for s in grp if s['host_lead']]),
                 sync_tail_ms=med([s['tail'] / 1e6 for s in grp if s['tail']]),
                 gaps_ms=med([s['gaps'] / 1e6 for s in grp]),
                 disturbed_frac=sum(s['disturbed'] for s in grp) / len(grp),
                 host_late_frac=sum(1 for s in grp if s['host_late_ns']) / len(grp),
                 gpu_stall_frac=sum(1 for s in grp if s['gpu_stall_ns']) / len(grp),
                 other_proc_frac=sum(1 for s in grp if any(e.startswith('other:') for e in s['evidence'])) / len(grp),
                 stretch_frac=sum(1 for s in grp if any(e.startswith('stretch') for e in s['evidence'])) / len(grp),
                 clock_frac=sum(1 for s in grp if any(e.startswith(('smclk', 'memclk')) for e in s['evidence'])) / len(grp),
                 host_late_ms_mean=sum(s['host_late_ns'] for s in grp) / len(grp) / 1e6,
                 gpu_stall_ms_mean=sum(s['gpu_stall_ns'] for s in grp) / len(grp) / 1e6,
                 slow_frac=len(slow) / len(grp),
                 slow_and_disturbed=sum(s['disturbed'] for s in slow),
                 bytes_per_step=tb, bytes_known_nodes=len(nbytes),
                 bytes_src=dict(collections.Counter(v[1] for v in nbytes.values())),
                 gbs_over_span=(tb / (rep['span']) if tb else None),
                 idle_windows=len(idle), idle_us=sum(w['len_us'] for w in idle),
                 classes={k: dict(raw_ms=round(v[0], 4), net_ms=round(v[1], 4), bytes=v[2], nodes=v[3],
                                  gbs_net=(round(v[2] / (v[1] * 1e6), 1) if v[1] and v[2] else None))
                          for k, v in sorted(cls.items(), key=lambda kv: -kv[1][1])})
        if pmres:
            g['pm'] = {k: v for k, v in pmres.items() if k not in ('series', 'derived')}
        summary['groups'].append(g)
    if G:
        summary['nvml'] = dict(samples=len(G), sm_mhz=dict(collections.Counter(x['sm'] for x in G).most_common(4)),
                               mem_mhz=dict(collections.Counter(x['mem'] for x in G).most_common(3)),
                               other_pids=sorted({p['pid'] for p in P if p['pid'] != pid}),
                               other_active_samples=sum(1 for p in P if p['pid'] != pid and p['sm'] > 0))
    M = load_mem(d)
    if M:
        summary['memory_mib'] = {f"{q}{'*' if q == pid else ''}:{k}:{proc_name(q)}": dict(min=min(v), max=max(v), last=v[-1])
                                 for (q, k), v in sorted(M.items())}
        summary['device_used_mib'] = dict(min=min(g['used'] for g in G), max=max(g['used'] for g in G)) if G else None
    json.dump(summary, open(os.path.join(d, 'summary.json'), 'w'), indent=1, default=str)
    report(summary)
    return summary


def report(s):
    print(f"gpuprof: {s['dir']}  records={s['records']} dropped={s['dropped']} steps={s['steps']}")
    for g in s['groups']:
        print(f"\n== group g{g['group']} sig={g['sig']} steps={g['steps']} nodes/step={g['nodes']} graph={g['graph']}")
        w, wc, sp = g['wall_ms'], g['wall_clean_ms'], g['span_ms']
        print(f"  wall  median {w['median']:.4f} p10 {w['p10']:.4f} p90 {w['p90']:.4f} ms | clean median {wc['median']:.4f} p10 {wc['p10']:.4f} (n={wc['n']})")
        print(f"  span  median {sp['median']:.4f} p10 {sp['p10']:.4f} ms | host lead {g['host_lead_ms']:.4f} sync tail {g['sync_tail_ms']:.4f} gaps {g['gaps_ms']:.4f} ms")
        print(f"  disturbed {g['disturbed_frac']:.1%} [host-late {g['host_late_frac']:.1%}, GPU-stall {g['gpu_stall_frac']:.1%}, stretched kernels {g['stretch_frac']:.1%}, other process {g['other_proc_frac']:.1%}, clock {g['clock_frac']:.1%}]  slow {g['slow_frac']:.1%} (slow & disturbed: {g['slow_and_disturbed']})")
        print(f"  mean per step: host-late {g['host_late_ms_mean']:.4f} ms, GPU-stall {g['gpu_stall_ms_mean']:.4f} ms")
        if g.get('pm'):
            print(f"  MEASURED (PM sampling): read {g['pm'].get('read_bytes_per_step', 0) / 1e9:.3f} GB/step, write {g['pm'].get('write_bytes_per_step', 0) / 1e9:.3f} GB/step; offset {g['pm'].get('offset_ns')} ns, corr {g['pm'].get('corr')} {g['pm'].get('note', '')}")
        if g['bytes_per_step']:
            print(f"  bytes/step {g['bytes_per_step'] / 1e9:.3f} GB from {g['bytes_src']}  -> {g['gbs_over_span']:.0f} GB/s over span; idle windows {g['idle_windows']} ({g['idle_us']:.0f} us)")
        print(f"  {'class':12s} {'raw ms':>8s} {'net ms':>8s} {'GB':>7s} {'GB/s net':>8s} nodes")
        for k, v in g['classes'].items():
            print(f"  {k:12s} {v['raw_ms']:8.4f} {v['net_ms']:8.4f} {v['bytes'] / 1e9:7.3f} {v['gbs_net'] or 0:8.0f} {v['nodes']}")
    if 'nvml' in s:
        print(f"\nNVML: {s['nvml']}")
    if 'memory_mib' in s:
        print(f"device used MiB {s.get('device_used_mib')}; per process (pid:G/C:name min/max/last): " +
              '; '.join(f"{k} {v['min']}/{v['max']}/{v['last']}" for k, v in s['memory_mib'].items()))

# ---------------------------------------------------------------- run


def wall_lines(path):
    out = []
    if not os.path.exists(path):
        return out
    for l in open(path, errors='replace'):
        # STEP {"wall_ms":..} lines, scan_steps RESULT {"what":"step",..,"ms":..}, bench-fwd "decode at N: X ms/token"
        m = (re.search(r'"?wall_ms"?\s*[:=]\s*([0-9.]+)', l) or re.search(r'"what":"step".*?"ms":([0-9.]+)', l)
             or re.search(r'decode at \d+: ([0-9.]+) ms/token', l))
        if m:
            out.append(float(m.group(1)))
    return out


def provenance(cmd):
    """binary sha256 + source commit of every executable named on the command line (a stale or foreign binary in a
    shared target directory then shows up in the data)"""
    out = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), cwd=os.getcwd(), binaries=[])
    words = []
    for w in cmd:
        words += re.findall(r'[^\s"\'<>]+', w)
    for w in words:
        if os.path.isfile(w) and os.access(w, os.X_OK) and not w.endswith('.sh'):
            h = hashlib.sha256(open(w, 'rb').read()).hexdigest()
            st = os.stat(w)
            src = None
            m = re.search(r'\.build/cargo-target/([^/]+)/', os.path.realpath(w))
            if m:
                ck = WS if m.group(1) == 'main' else os.path.join(WS, '.worktrees', m.group(1))
                if os.path.isdir(ck):
                    try:
                        head = subprocess.run(['git', '-C', ck, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
                        dirty = subprocess.run(['git', '-C', ck, 'status', '--porcelain', '--', 'serving-engine/runtime'], capture_output=True, text=True).stdout.strip()
                        src = dict(checkout=ck, head=head, runtime_dirty=bool(dirty))
                    except OSError:
                        pass
            out['binaries'].append(dict(path=os.path.realpath(w), sha256=h, mtime=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(st.st_mtime)), source=src))
    return out


def cmd_run(a):
    out = a.out or os.path.join(WS, '.cache/artifacts/gpuprof', time.strftime('%Y%m%d-%H%M%S'))
    os.makedirs(out, exist_ok=True)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == '--' else a.cmd
    with open(os.path.join(out, 'cmd.txt'), 'w') as f:
        f.write(' '.join(cmd) + '\n')
    json.dump(provenance(cmd), open(os.path.join(out, 'provenance.json'), 'w'), indent=1)
    env = dict(os.environ)
    if a.overhead:
        with open(os.path.join(out, 'plain.log'), 'w') as lf:
            subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    env['GPUPROF_OUT'] = out
    env['GPUPROF_NVML_MS'] = str(a.nvml_ms)
    if a.no_launches:
        env['GPUPROF_LAUNCHES'] = '0'
    for f in ('.owner', '.first_graph'):
        try:
            os.remove(os.path.join(out, f))
        except OSError:
            pass
    pmp = None
    if a.pm_ns:   # device-wide DRAM counters from a separate sampler process; only meaningful in a --quiet hold
        penv = {k: v for k, v in os.environ.items() if k != 'CUDA_INJECTION64_PATH'}
        pmp = subprocess.Popen([os.path.join(os.path.dirname(LIB), 'gpuprof_pm'), out, str(a.pm_ns), str(a.pm_start)], env=penv,
                               stdout=open(os.path.join(out, 'pm.log'), 'w'), stderr=subprocess.STDOUT)
        time.sleep(1.5)
    if a.manifest:   # engine kernel->tensor manifest; costs host time per launch in eager mode (first captures only)
        env['INKLING_PROF_MANIFEST'] = os.path.join(out, 'manifest.tsv')
    env['CUDA_INJECTION64_PATH'] = LIB      # the driver loads the tracer into CUDA processes only
    with open(os.path.join(out, 'stdout.log'), 'w') as lf:
        rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if pmp:
        pmp.terminate()
        try:
            pmp.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pmp.kill()
    print(f"gpuprof run: rc={rc} -> {out}")
    if a.overhead:
        p, t = wall_lines(os.path.join(out, 'plain.log')), wall_lines(os.path.join(out, 'stdout.log'))
        if p and t:
            o = dict(plain_median_ms=med(p), traced_median_ms=med(t), plain_p10=pct(p, 10), traced_p10=pct(t, 10),
                     overhead_pct=100 * (med(t) / med(p) - 1), overhead_p10_pct=100 * (pct(t, 10) / pct(p, 10) - 1))
            json.dump(o, open(os.path.join(out, 'overhead.json'), 'w'), indent=1)
            print(f"overhead: plain median {o['plain_median_ms']:.4f} ms, traced {o['traced_median_ms']:.4f} ms ({o['overhead_pct']:+.2f} %); p10 {o['overhead_p10_pct']:+.2f} %")
    a.dir = out
    analyze(out, a)
    return rc

# ---------------------------------------------------------------- diff


def load_group(d, gi):
    s = json.load(open(os.path.join(d, 'summary.json')))
    g = s['groups'][gi]
    rows = []
    with open(os.path.join(d, f'g{gi}', 'nodes.tsv')) as f:
        hdr = next(f).rstrip('\n').split('\t')
        for l in f:
            rows.append(dict(zip(hdr, l.rstrip('\n').split('\t'))))
    return g, rows


def cmd_diff(a):
    ga, ra = load_group(a.a, a.group)
    gb, rb = load_group(a.b, a.group_b if a.group_b is not None else a.group)
    ia = {r['key']: r for r in ra}; ib = {r['key']: r for r in rb}
    keys = [r['key'] for r in ra] + [r['key'] for r in rb if r['key'] not in ia]
    rows = []
    for k in keys:
        x, y = ia.get(k), ib.get(k)
        f = lambda r, c: float(r[c]) if r else 0.0
        rows.append(dict(key=k, cls=(x or y)['class'], dnet=f(y, 'net_us') - f(x, 'net_us'),
                         ddur=f(y, 'dur_us') - f(x, 'dur_us'), dgap=f(y, 'gap_before_us') - f(x, 'gap_before_us'),
                         a_net=f(x, 'net_us'), b_net=f(y, 'net_us'), only=('A' if not y else 'B' if not x else '')))
    out = os.path.join(a.b, 'diff_vs_' + os.path.basename(os.path.normpath(a.a)) + '.tsv')
    with open(out, 'w') as f:
        f.write('key\tclass\ta_net_us\tb_net_us\td_net_us\td_dur_us\td_gap_before_us\tonly_in\n')
        for r in rows:
            f.write(f"{r['key']}\t{r['cls']}\t{r['a_net']:.3f}\t{r['b_net']:.3f}\t{r['dnet']:.3f}\t{r['ddur']:.3f}\t{r['dgap']:.3f}\t{r['only']}\n")
    print(f"A {a.a}\nB {a.b}")
    for lab, k in (('wall median', 'wall_ms'), ('wall clean median', 'wall_clean_ms'), ('span median', 'span_ms')):
        print(f"  {lab:18s} A {ga[k]['median']:.4f}  B {gb[k]['median']:.4f}  B-A {gb[k]['median'] - ga[k]['median']:+.4f} ms")
    for lab, k in (('host lead', 'host_lead_ms'), ('sync tail', 'sync_tail_ms'), ('gaps in span', 'gaps_ms')):
        print(f"  {lab:18s} A {ga[k]:.4f}  B {gb[k]:.4f}  B-A {gb[k] - ga[k]:+.4f} ms")
    print(f"  disturbed frac     A {ga['disturbed_frac']:.0%}  B {gb['disturbed_frac']:.0%}")
    dn = sum(r['dnet'] for r in rows); dg = sum(r['dgap'] for r in rows)
    print(f"  sum d(net) {dn / 1e3:+.4f} ms + sum d(gap) {dg / 1e3:+.4f} ms = d(span) {(dn + dg) / 1e3:+.4f} ms (medians of per-node medians; approx.)")
    bycls = collections.defaultdict(float)
    for r in rows:
        bycls[r['cls']] += r['dnet']
    print('  by class d(net) us: ' + '  '.join(f"{k} {v:+.1f}" for k, v in sorted(bycls.items(), key=lambda kv: -abs(kv[1]))))
    print(f"  top nodes by |d(net)|:")
    for r in sorted(rows, key=lambda r: -abs(r['dnet']))[:a.top]:
        print(f"    {r['key']:36s} {r['cls']:11s} A {r['a_net']:8.2f}  B {r['b_net']:8.2f}  d {r['dnet']:+7.2f} us  (dur {r['ddur']:+.2f}, gap {r['dgap']:+.2f}) {r['only']}")
    print(f"-> {out}")

# ---------------------------------------------------------------- counters (ncu, graph-node replay)


NCU = os.environ.get('NCU', '/usr/local/cuda-13.0/bin/ncu')
METRICS = {
    'dram_read_bytes': 'dram__bytes_op_read.sum',    # GB202 name (dram__bytes_read.sum is silently dropped by ncu here)
    'dram_write_bytes': 'dram__bytes_op_write.sum',
    'l2_hit_pct': 'lts__t_sector_hit_rate.pct',
    'l2_read_sectors': 'lts__t_sectors_op_read.sum',
    'l1_to_l2_read_sectors': 'lts__t_sectors_srcunit_tex_op_read.sum',
    'sm_active_pct': 'sm__cycles_active.avg.pct_of_peak_sustained_elapsed',
    'warps_active_pct': 'sm__warps_active.avg.pct_of_peak_sustained_active',
    'dram_pct_peak': 'dram__throughput.avg.pct_of_peak_sustained_elapsed',
    'time_ns': 'gpu__time_duration.sum',
}


def cmd_counters(a):
    out = a.out or os.path.join(WS, '.cache/artifacts/gpuprof', time.strftime('%Y%m%d-%H%M%S') + '-ncu')
    os.makedirs(out, exist_ok=True)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == '--' else a.cmd
    mets = list(METRICS.values()) + (a.metrics.split(',') if a.metrics else [])
    nc = [NCU, '--graph-profiling', 'node', '--metrics', ','.join(mets), '--csv', '--page', 'raw',
          '--cache-control', a.cache, '--clock-control', a.clock, '--log-file', os.path.join(out, 'ncu.log')]
    if a.kernel_regex:
        nc += ['-k', 'regex:' + a.kernel_regex]
    if a.launch_skip:
        nc += ['--launch-skip', str(a.launch_skip)]
    if a.launch_count:
        nc += ['--launch-count', str(a.launch_count)]
    env = dict(os.environ)
    if a.range:   # engine: profile only graph steps N..N+M-1 (INKLING_PROF_RANGE -> cuProfilerStart/Stop)
        env['INKLING_PROF_RANGE'] = a.range
        nc[1:1] = ['--profile-from-start', 'off']
    with open(os.path.join(out, 'ncu.csv'), 'w') as f, open(os.path.join(out, 'stdout.log'), 'w') as lf:
        rc = subprocess.run(nc + cmd, env=env, stdout=f, stderr=lf).returncode
    with open(os.path.join(out, 'cmd.txt'), 'w') as f:
        f.write(' '.join(nc + cmd) + '\n')
    # with --log-file, ncu writes the CSV page into the log; take whichever file holds it
    src = os.path.join(out, 'ncu.csv')
    if not any(l.startswith('"ID"') for l in open(src, errors='replace')):
        src = os.path.join(out, 'ncu.log')
    n = ncu_to_counters(src, os.path.join(out, 'counters.tsv'))
    print(f"gpuprof counters: rc={rc} kernels={n} -> {out}/counters.tsv")
    return rc


def ncu_to_counters(csvp, outp):
    import csv
    rows = []
    with open(csvp, newline='', errors='replace') as f:
        lines = [l for l in f if l.startswith('"')]
    if not lines:
        return 0
    rd = csv.reader(lines)
    hdr = next(rd)
    units = next(rd)
    for r in rd:
        rows.append(dict(zip(hdr, r)))
    inv = {v: k for k, v in METRICS.items()}
    cnt = collections.Counter()

    def num(v, unit):
        try:
            x = float(v.replace(',', ''))
        except ValueError:
            return ''
        scale = {'Kbyte': 1e3, 'Mbyte': 1e6, 'Gbyte': 1e9, 'Tbyte': 1e12, 'byte': 1, 'usecond': 1e3, 'msecond': 1e6,
                 'nsecond': 1, 'KB': 1e3, 'MB': 1e6, 'GB': 1e9}.get(unit, 1)
        return x * scale
    u = dict(zip(hdr, units))
    with open(outp, 'w') as f:
        f.write('key\tname\t' + '\t'.join(METRICS.keys()) + '\n')
        for r in rows:
            name = demangle(r.get('Kernel Name', '?'))
            k = f"{name}#{cnt[name]}"; cnt[name] += 1
            vals = [num(r.get(METRICS[m], ''), u.get(METRICS[m], '')) for m in METRICS]
            f.write(f"{k}\t{name}\t" + '\t'.join(str(v) for v in vals) + '\n')
    return len(rows)

# ---------------------------------------------------------------- prefill


def cmd_prefill(a):
    """per-chunk component breakdown: every step (not only the dominant group), net CP per class vs step index"""
    recs = load_trace(a.dir)
    host = load_host(a.dir)
    steps = split_steps(recs, host, a.min_nodes)
    classes = [c for c, _ in CLASSES] + ['other']
    classes = list(dict.fromkeys(classes))
    out = os.path.join(a.dir, 'prefill.tsv')
    with open(out, 'w') as f:
        f.write('step\tnodes\twall_ms\tspan_ms\tgaps_ms\t' + '\t'.join(c + '_ms' for c in classes) + '\n')
        for i, st in enumerate(steps):
            keyed(st['recs']); critical_path(st['recs'])
            t0 = st['recs'][0]['s']; t1 = max(r['e'] for r in st['recs'])
            per = collections.Counter()
            for r in st['recs']:
                per[klass(r['name'])] += r['net']
            wall = (st['sync'] - st['prev']) / 1e6 if st['sync'] and st['prev'] else 0
            f.write(f"{i}\t{len(st['recs'])}\t{wall:.3f}\t{(t1 - t0) / 1e6:.3f}\t{sum(r['gap'] for r in st['recs']) / 1e6:.3f}\t"
                    + '\t'.join(f"{per[c] / 1e6:.3f}" for c in classes) + '\n')
    print(open(out).read() if a.print else f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='sub', required=True)

    def common(p):
        p.add_argument('--peak-gbs', type=float, default=1792.0)
        p.add_argument('--bin-us', type=float, default=2.0)
        p.add_argument('--idle-frac', type=float, default=0.5)
        p.add_argument('--min-idle-us', type=float, default=4.0)
        p.add_argument('--min-nodes', type=int, default=50)
        p.add_argument('--min-steps', type=int, default=3)
        p.add_argument('--slow-tol', type=float, default=0.03)
        p.add_argument('--gap-us', type=float, default=30.0, help='gaps inside a step at least this long are classified host-late / GPU-stall')
        p.add_argument('--counters')
        p.add_argument('--manifest-from', help='manifest.tsv of another run of the same configuration')
        p.add_argument('--nvml-ms', type=int, default=50)
    p = sp.add_parser('run'); common(p)
    p.add_argument('--out'); p.add_argument('--no-launches', action='store_true'); p.add_argument('--overhead', action='store_true')
    p.add_argument('--manifest', action='store_true', help='also have the engine write its kernel->tensor manifest')
    p.add_argument('--pm-ns', type=int, default=0, help='CUPTI PM sampling of DRAM bytes every N ns (>= 2000; quiet holds only)')
    p.add_argument('--pm-start', default='graph', help="'graph' (default): PM sampling starts at the traced program's first CUDA-graph launch; or seconds after start")
    p.add_argument('cmd', nargs=argparse.REMAINDER)
    p = sp.add_parser('analyze'); common(p); p.add_argument('dir')
    p = sp.add_parser('diff'); p.add_argument('a'); p.add_argument('b')
    p.add_argument('--group', type=int, default=0); p.add_argument('--group-b', type=int); p.add_argument('--top', type=int, default=25)
    p = sp.add_parser('counters'); p.add_argument('--out'); p.add_argument('--metrics')
    p.add_argument('--kernel-regex'); p.add_argument('--launch-skip', type=int, default=0); p.add_argument('--launch-count', type=int, default=0)
    p.add_argument('--cache', default='all', choices=['all', 'none']); p.add_argument('--clock', default='none', choices=['base', 'none'])
    p.add_argument('--range', help='N:M - engine graph steps N..N+M-1 only (needs a runtime with cuda::prof)')
    p.add_argument('cmd', nargs=argparse.REMAINDER)
    p = sp.add_parser('prefill'); p.add_argument('dir'); p.add_argument('--min-nodes', type=int, default=50); p.add_argument('--print', action='store_true')
    a = ap.parse_args()
    if a.sub == 'run':
        sys.exit(cmd_run(a))
    if a.sub == 'analyze':
        analyze(a.dir, a)
    elif a.sub == 'diff':
        cmd_diff(a)
    elif a.sub == 'counters':
        sys.exit(cmd_counters(a))
    elif a.sub == 'prefill':
        cmd_prefill(a)


if __name__ == '__main__':
    main()
