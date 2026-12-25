# Alarm storm simulation: HTTP vs CoAP, network vs processor.
import numpy as np, csv, json, math
from scipy import stats
from numba import njit

# S = from a source, A = assumed
BASE = dict(payload=25,              # S, bytes
            ip=20,                   # S, bytes
            R=100e6,                 # A, link bit/s
            rtt=0.050,               # A, s
            loss=0.01,               # A
            W=10.0,                  # S, storm window (3GPP)
            tcpu=0.5e-3,             # A, s per alarm
            parse_per_byte=0.1e-6,   # A, s per header byte
            copies=1,                # A
            deadline=20.0)           # S, s
PROTO = {"HTTP": dict(app=120, tr=20, setup_rtt=1.0, setup_bytes=120, rto=1.0),
         "CoAP": dict(app=16,  tr=8,  setup_rtt=0.0, setup_bytes=0,   rto=2.0)}
PROTOS, CORES, REPS = ["HTTP", "CoAP"], [1, 4, 16], 30
SIZES = [100, 1_000, 10_000, 30_000, 100_000, 300_000, 500_000, 1_000_000]


def link_queue(arrive, service):
    # FIFO link (Lindley)
    S = np.cumsum(service)
    return np.maximum.accumulate(arrive - (S - service)) + S


@njit
def cores_queue(arrive, service, c):
    free = np.zeros(c)
    done = np.empty_like(arrive)
    for i in range(arrive.size):
        k = np.argmin(free)
        start = max(arrive[i], free[k])
        free[k] = start + service[i]
        done[i] = free[k]
    return done


def run_once(proto, N, c, rng, p=BASE, trace=None):
    q = PROTO[proto]
    send = p["W"] * rng.beta(3, 4, N)
    send = np.sort(np.concatenate([send + k for k in range(p["copies"])]))
    M = send.size
    pkt = p["payload"] + q["app"] + q["tr"] + p["ip"]
    ready = send + q["setup_rtt"] * p["rtt"]
    lost = rng.random(M) < p["loss"]
    bits = 8 * (pkt + q["setup_bytes"] + lost * pkt)
    left = link_queue(ready, bits / p["R"])
    rto = q["rto"] * (rng.uniform(1, 1.5, M) if proto == "CoAP" else 1.0)
    arrive = left + p["rtt"] / 2 + lost * rto
    order = np.argsort(arrive, kind="stable")
    a = arrive[order]
    t_alarm = p["tcpu"] + p["parse_per_byte"] * q["app"]
    service = rng.exponential(t_alarm, M)
    done = cores_queue(a, service, c)
    if trace is not None:  # used by simpy_check.py
        trace.update(send=send, ready=ready, bits=bits, lost=lost, rto=rto,
                     arrive=arrive, order=order, service=service, done=done)
    net, proc, tot = a - send[order], done - a, done - send[order]
    return dict(net=net.mean(), proc=proc.mean(), tot=tot.mean(), tot95=np.percentile(tot, 95),
                ontime=(tot <= p["deadline"]).mean(), finish=done.max(),
                kbytes=(M * (pkt + q["setup_bytes"]) + lost.sum() * pkt) / 1e3)


def ci95(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def tipping_points(proto, c, grid, reps, rng, p=BASE):
    diff = []
    for N in grid:
        runs = [run_once(proto, N, c, rng, p) for _ in range(reps)]
        diff.append(np.log(np.mean([r["proc"] for r in runs])) - np.log(np.mean([r["net"] for r in runs])))
    points = []
    for i in range(1, len(grid)):
        if np.sign(diff[i - 1]) != np.sign(diff[i]):
            f = -diff[i - 1] / (diff[i] - diff[i - 1])
            points.append(round(math.exp(math.log(grid[i - 1]) + f * math.log(grid[i] / grid[i - 1]))))
    return points


def refine(proto, c, x, rng, p=BASE):
    grid = np.geomspace(0.85 * x, 1.15 * x, 9).round().astype(int)
    pts = tipping_points(proto, c, grid, REPS, rng, p)
    return pts[0] if pts else x


def validate(rng):
    # M/D/1 (link) and M/M/4 (cores) against exact results
    lam, n = 50_000.0, 4_000_000
    a = np.cumsum(rng.exponential(1 / lam, n))
    s = 1.6e-5
    md1 = lam * s * s / (2 * (1 - lam * s))
    e1 = abs((link_queue(a, np.full(n, s)) - a - s).mean() - md1) / md1
    c, mu = 4, 1 / 6e-5
    A, r = lam / mu, lam / (c * mu)
    tail = A**c / math.factorial(c) / (1 - r)
    wait = tail / (sum(A**k / math.factorial(k) for k in range(c)) + tail) / (c * mu - lam)
    e2 = abs((cores_queue(a, rng.exponential(1 / mu, n), c) - a).mean() - (wait + 1 / mu)) / (wait + 1 / mu)
    print(f"M/D/1 error {e1:.2%}, M/M/4 error {e2:.2%}")
    return dict(md1_error=e1, mmc_error=e2)


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    val = validate(rng)

    rows, tot = [], {}
    for proto in PROTOS:
        for c in CORES:
            for N in SIZES:
                runs = [run_once(proto, N, c, rng) for _ in range(REPS)]
                tot[proto, c, N] = [r["tot"] for r in runs]
                row = dict(protocol=proto, cores=c, N=N)
                for k in runs[0]:
                    row[k], row[k + "_ci"] = ci95([r[k] for r in runs])
                rows.append(row)
            print(proto, c, "cores done")
    # Tables IV and V use these rows (mean and 95% CI)
    with open("results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Table IV: HTTP vs CoAP, Welch's t-test on the 30 runs
    with open("table4_welch.csv", "w") as f:
        f.write("cores,N,http_s,coap_s,gap_pct,p\n")
        for c in CORES:
            for N in SIZES:
                h, k = np.mean(tot["HTTP", c, N]), np.mean(tot["CoAP", c, N])
                p_val = stats.ttest_ind(tot["HTTP", c, N], tot["CoAP", c, N], equal_var=False).pvalue
                f.write(f"{c},{N},{h},{k},{100 * (h - k) / h},{p_val}\n")
    # Fig. 3: share missing the deadline and time to clear the storm
    with open("fig3_deadline.csv", "w") as f:
        f.write("protocol,cores,N,missed_pct,clear_s\n")
        for r in rows:
            f.write(f"{r['protocol']},{r['cores']},{r['N']},{100 * (1 - r['ontime'])},{r['finish']}\n")

    # Table III: tipping points, rough grid then refine
    rng = np.random.default_rng(11)
    grid = np.unique(np.round(np.logspace(4, 6.5, 26))).astype(int)
    tipping = {}
    with open("table3_tipping_points.csv", "w") as f:
        f.write("protocol,cores,tipping_point\n")
        for proto in PROTOS:
            for c in CORES:
                tipping[proto, c] = [refine(proto, c, x, rng) for x in tipping_points(proto, c, grid, 5, rng)]
                for x in tipping[proto, c]:
                    f.write(f"{proto},{c},{x}\n")
                print(proto, c, "cores:", tipping[proto, c])

    # Table VI: 4 cores, one change at a time, as a ratio to Table III
    # steps of about 10%, so a narrow range between two crossings is not skipped
    rng = np.random.default_rng(2026)
    grid = np.geomspace(3_000, 1_200_000, 61).round().astype(int)
    tests = {"W=5 s": {"W": 5.0}, "W=30 s": {"W": 30.0}, "W=60 s": {"W": 60.0},
             "2 copies": {"copies": 2}, "3 copies": {"copies": 3},
             "time per alarm 0.1 ms": {"tcpu": 0.1e-3}, "time per alarm 2 ms": {"tcpu": 2e-3},
             "link 10 Mb/s": {"R": 10e6}, "link 1000 Mb/s": {"R": 1000e6},
             "RTT 20 ms": {"rtt": 0.020}, "RTT 200 ms": {"rtt": 0.200},
             "loss 0.1%": {"loss": 0.001}, "loss 5.0%": {"loss": 0.05}}
    conditions = {}
    for name, change in tests.items():
        p = dict(BASE, **change)
        conditions[name] = {}
        for proto in PROTOS:
            pts = tipping_points(proto, 4, grid, 5, rng, p)
            pts = [round(np.mean([refine(proto, 4, x, rng, p) for _ in range(3)])) for x in pts]
            ratio = round(pts[0] / tipping[proto, 4][0], 2) if pts else None
            conditions[name][proto] = dict(tipping_points=pts, ratio=ratio)
        print(name, conditions[name])
    json.dump(dict(validation=val, conditions=conditions), open("table6_sensitivity.json", "w"), indent=1)

    # Fig. 2: delay curves, extra points near each tipping point
    rng = np.random.default_rng(21)
    base = np.unique(np.round(np.logspace(2, 6, 25))).astype(int)
    with open("fig2_delay.csv", "w") as f:
        f.write("protocol,cores,N,net,proc\n")
        for proto in PROTOS:
            for c in CORES:
                Ns = set(base.tolist())
                for x in tipping[proto, c]:
                    Ns |= set(np.round(np.geomspace(0.8 * x, 1.25 * x, 9)).astype(int).tolist())
                for N in sorted(Ns):
                    runs = [run_once(proto, N, c, rng) for _ in range(10)]
                    f.write(f"{proto},{c},{N},{np.mean([r['net'] for r in runs])},{np.mean([r['proc'] for r in runs])}\n")
