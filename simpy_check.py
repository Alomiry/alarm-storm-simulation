# Cross-check with SimPy: rebuild both stages and feed them the same storms.
import simpy, numpy as np, pandas as pd
import alarm_storm_sim_simple as sim
from itertools import product


def reference(arrival, service, capacity):
    env = simpy.Environment()
    res = simpy.Resource(env, capacity=capacity)
    finish = np.empty(len(arrival))

    def alarm(i):
        with res.request() as req:
            yield req
            yield env.timeout(float(service[i]))
            finish[i] = env.now

    def generate():
        for i, t in enumerate(arrival):
            yield env.timeout(float(t) - env.now)
            env.process(alarm(i))

    env.process(generate())
    env.run()
    return finish


def check(proto, c, N, extra=0):
    p, d = sim.BASE, {}
    result = sim.run_once(proto, N, c, np.random.default_rng(2026), trace=d)

    left = reference(d["ready"], d["bits"] / p["R"], 1)
    arrive = left + p["rtt"] / 2 + d["lost"] * d["rto"]
    order = np.argsort(arrive, kind="stable")
    done = reference(arrive[order], d["service"], c + extra)

    net_err = np.max(np.abs(arrive - d["arrive"]))
    cpu_err = np.max(np.abs(done - d["done"]))
    status = "PASS" if max(net_err, cpu_err) <= 1e-9 else "FAIL"
    return [proto, c, N, net_err, cpu_err, result["tot"], np.mean(done - d["send"][order]), status]


if __name__ == "__main__":
    rows = [check(*x) for x in product(["HTTP", "CoAP"], [1, 4, 16], [1000, 50000, 200000])]
    print(pd.DataFrame(rows, columns=["proto", "cores", "N", "net diff", "cpu diff",
                                      "mean (ours)", "mean (SimPy)", "status"]).to_string())
    # sanity: one extra core in SimPy should fail
    print("extra core:", check("CoAP", 4, 50000, extra=1))
