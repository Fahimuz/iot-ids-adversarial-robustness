"""Step 5 - resource profile of each frozen deployment pipeline (principal split), measured on an otherwise idle
machine in a fresh single-threaded process per model: warmed batch-1 and batch-128 latency, throughput, CPU time
per 10,000 predictions, and peak resident memory (Windows peak working set; import-only process as baseline)."""
import os, sys, json, subprocess
from common import CACHE

CHILD = r'''
import os, sys, pickle, json, time, psutil, numpy as np
os.environ["IDS_THREADS"] = "1"
import torch; torch.set_num_threads(1)
import sklearn.ensemble, sklearn.linear_model, sklearn.tree, sklearn.isotonic
sys.path.insert(0, sys.argv[3])
import lib
name, cache = sys.argv[1], sys.argv[2]
X = np.load(os.path.join(cache, "xraw_sample_s0.npy")); out = {}
if name != "baseline":
    pipe = pickle.load(open(os.path.join(cache, "models", f"pipe_s0_{name}.pkl"), "rb"))
    out["lat1_med"], out["lat1_p95"] = lib.latency(pipe.decide, X, batch=1, n=5000, warm=500)
    out["lat128_med"], out["lat128_p95"] = lib.latency(pipe.decide, X, batch=128, n=140, warm=15)
    out["throughput_b1"] = 1e3 / out["lat1_med"]; out["throughput_b128"] = 128e3 / out["lat128_med"]
    t0 = time.process_time(); pipe.decide(X[:10000]); out["cpu_s_per_10k_batch"] = time.process_time() - t0
    t0 = time.process_time()
    for i in range(10000): pipe.decide(X[i:i + 1])
    out["cpu_s_per_10k_b1"] = time.process_time() - t0
    if name == "RF":
        pipe.model.use_flat = False
        out["lat_sklearn"], out["lat_sklearn_p95"] = lib.latency(pipe.decide, X, batch=1, n=500, warm=50)
out["peak_rss"] = psutil.Process().memory_info().peak_wset / 2**20
print("JSON" + json.dumps(out))
'''
if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__)); res = {}
    for name in ["baseline", "LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]:
        runs = []
        for _ in range(3):
            o = subprocess.run([sys.executable, "-c", CHILD, name, CACHE, here], capture_output=True, text=True)
            line = [l for l in o.stdout.splitlines() if l.startswith("JSON")]
            if not line: print(o.stderr[-2000:]); raise SystemExit(1)
            runs.append(json.loads(line[0][4:]))
        res[name] = {k: sorted(r[k] for r in runs)[1] for k in runs[0]}          # median of three processes
        print(name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
    json.dump(res, open(os.path.join(CACHE, "resources.json"), "w"), indent=1)
