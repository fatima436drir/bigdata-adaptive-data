"""Benchmark Fashion-MNIST : CSV, Parquet, Binary (naïf et ciblé), Mmap.

Depuis la racine du projet :
    python benchmark.py                      # tout : scales 1 2 5 10, 5 répétitions
    python benchmark.py --scales 1 --runs 5  # essai plus court
    python benchmark.py --report-only        # refaire tableaux et graphiques
Résultats dans results/partie3_v2/ (les anciens résultats ne sont pas touchés).
"""
import argparse, json, random, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / "data" / "raw" / "x_train.npy").exists()), Path.cwd())
OUT = ROOT / "results" / "partie3_v2"
LOADERS = ["csv", "parquet", "binary_naif", "binary_cible", "mmap"]
SCENARIOS = ["sequential", "random", "shuffled_batches", "repeated_epochs", "mixed"]
SEED, PIX = 42, 784
# ---------------------------------------------------------------- données
def paths(k):
    d = ROOT / "data"
    if k == 1:
        return {"csv": d / "canonical" / "fashion_mnist.csv", "parquet": d / "parquet",
                "binary": d / "binary_shard", "mmap": d / "mmap"}
    r = d / "_scaling_v2" / f"x{k}"
    return {"csv": r / "fashion_mnist.csv", "parquet": r / "parquet",
            "binary": r / "binary_shard", "mmap": r / "mmap"}


def raw():
    return (np.load(ROOT / "data/raw/x_train.npy"), np.load(ROOT / "data/raw/y_train.npy"))


def prepare(k):
    if k == 1:
        return
    import pyarrow.parquet as pq
    p, root = paths(k), paths(k)["csv"].parent
    if (root / ".complete").exists():
        return
    shutil.rmtree(root, ignore_errors=True)
    for key in ("parquet", "binary", "mmap"):
        p[key].mkdir(parents=True)
    x, y = raw()
    n0 = len(x)
    text = paths(1)["csv"].read_bytes()
    cut = text.index(b"\n") + 1
    body = text[cut:] if text.endswith(b"\n") else text[cut:] + b"\n"
    with open(p["csv"], "wb") as f:
        f.write(text[:cut])
        for _ in range(k):
            f.write(body)
    table = pq.read_table(paths(1)["parquet"])
    with pq.ParquetWriter(p["parquet"] / "part-0.parquet", table.schema) as w:
        for _ in range(k):
            w.write_table(table)
    xx, yy = np.concatenate([x] * k), np.concatenate([y] * k)
    np.save(p["mmap"] / "x_train.npy", xx)
    np.save(p["mmap"] / "y_train.npy", yy)
    size = 6000
    for s, a in enumerate(range(0, n0 * k, size)):
        (p["binary"] / f"train_images_{s:03d}.bin").write_bytes(xx[a:a + size].tobytes())
        (p["binary"] / f"train_labels_{s:03d}.bin").write_bytes(yy[a:a + size].tobytes())
    (p["binary"] / "manifest.json").write_text(
        json.dumps({"total_samples": n0 * k, "shard_size": size}))
    (root / ".complete").write_text("ok")


def check_data(k, n0):
    """Vérifie que chaque format contient bien k * n0 lignes (rend les tailles en Mio)."""
    import pyarrow.parquet as pq
    p, n = paths(k), n0 * k
    with open(p["csv"], "rb") as f:
        rows, last = -1, b"\n"
        while chunk := f.read(8 * 2**20):
            rows += chunk.count(b"\n")
            last = chunk[-1:]
    rows += last != b"\n"
    counts = {
        "csv": rows,
        "parquet": sum(pq.ParquetFile(f).metadata.num_rows for f in p["parquet"].glob("*.parquet")),
        "binary": sum(f.stat().st_size for f in p["binary"].glob("train_labels_*.bin")),
        "mmap": len(np.load(p["mmap"] / "x_train.npy", mmap_mode="r")),
    }
    bad = {key: v for key, v in counts.items() if v != n}
    if bad:
        raise SystemExit(f"Scale {k} : attendu {n} lignes, trouvé {bad}")
    files = {"csv": [p["csv"]], "parquet": p["parquet"].glob("*.parquet"),
             "binary": p["binary"].glob("*.bin"), "mmap": p["mmap"].glob("*.npy")}
    return {key: sum(f.stat().st_size for f in v) / 2**20 for key, v in files.items()}
# ---------------------------------------------------------------- loaders
def make_loader(name, k):
    p = paths(k)
    if name in ("csv", "parquet"):
        if name == "csv":
            df = pd.read_csv(p["csv"], dtype=np.uint8)
        else:
            df = pd.read_parquet(p["parquet"])
        x = np.ascontiguousarray(df.drop(columns=["label"]).to_numpy(dtype=np.uint8))
        y = df["label"].to_numpy(dtype=np.uint8)
        return lambda i: (x[i].reshape(-1, 28, 28), y[i]), len(y)

    if name == "mmap":
        x = np.load(p["mmap"] / "x_train.npy", mmap_mode="r")
        y = np.load(p["mmap"] / "y_train.npy", mmap_mode="r")
        return lambda i: (x[i], y[i]), len(y)

    d = p["binary"]
    info = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    size = int(info["shard_size"])

    def naive(idx):
        xb = np.empty((len(idx), 28, 28), np.uint8)
        yb = np.empty(len(idx), np.uint8)
        cache = {}
        for pos, i in enumerate(idx):
            s, loc = divmod(int(i), size)
            if s not in cache:
                cache[s] = (np.fromfile(d / f"train_images_{s:03d}.bin", np.uint8).reshape(-1, 28, 28),
                            np.fromfile(d / f"train_labels_{s:03d}.bin", np.uint8))
            xb[pos], yb[pos] = cache[s][0][loc], cache[s][1][loc]
        return xb, yb

    def targeted(idx):
        xb = np.empty((len(idx), PIX), np.uint8)
        yb = np.empty(len(idx), np.uint8)
        shards = idx // size
        for s in np.unique(shards):
            pos = np.flatnonzero(shards == s)
            rows, inv = np.unique(idx[pos] % size, return_inverse=True)
            out = np.empty((len(rows), PIX), np.uint8)
            cuts = np.flatnonzero(np.diff(rows) != 1) + 1
            with open(d / f"train_images_{s:03d}.bin", "rb", buffering=0) as f:
                for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(rows)]):
                    f.seek(int(rows[a]) * PIX)
                    if f.readinto(out[a:b]) != (b - a) * PIX:
                        raise IOError("lecture incomplète")
            labels = np.fromfile(d / f"train_labels_{s:03d}.bin", np.uint8)
            xb[pos], yb[pos] = out[inv], labels[rows][inv]
        return xb.reshape(-1, 28, 28), yb

    return (naive if name == "binary_naif" else targeted), int(info["total_samples"])
# ---------------------------------------------------------------- scénarios
def batches(scenario, n, bs, limit, seed):
    """Liste des époques ; chaque époque est une liste de tableaux d'indices."""
    rng = np.random.default_rng(seed)
    total = (n + bs - 1) // bs
    m = min(limit or total, total)
    seq = [np.arange(i * bs, min((i + 1) * bs, n)) for i in range(total)]
    if scenario == "sequential":
        return [seq[:m]]
    if scenario == "random":            # tirage avec remise à chaque batch
        return [[rng.integers(0, n, bs) for _ in range(m)]]
    if scenario == "shuffled_batches":  # batchs contigus, ordre mélangé
        return [[seq[i] for i in rng.permutation(total)[:m]]]
    if scenario == "repeated_epochs":   # 3 époques, mêmes images, nouvel ordre
        pool = rng.permutation(n)[:min(m * bs, n)]
        out = []
        for _ in range(3):
            perm = rng.permutation(pool)
            out.append([perm[i:i + bs] for i in range(0, len(perm), bs)])
        return out
    # mixed : un batch séquentiel, puis un batch aléatoire, etc.
    return [[seq[i] if i % 2 == 0 else rng.integers(0, n, bs) for i in range(m)]]
# ---------------------------------------------------------------- mesure (processus séparé)
def hwm():
    """Pic mémoire du processus en Mio (Windows ou Linux, 0 sinon)."""
    v = getattr(psutil.Process().memory_info(), "peak_wset", 0) / 2**20
    status = Path("/proc/self/status")
    if not v and status.exists():
        v = int(status.read_text().split("VmHWM:")[1].split()[0]) / 1024
    return v


def worker(c):
    proc = psutil.Process()
    rss = lambda: proc.memory_info().rss / 2**20
    cpu = lambda: sum(proc.cpu_times()[:2])
    ref_x, ref_y = raw()
    n0 = len(ref_x)
    ref_sum = ref_x.reshape(n0, -1).sum(1, dtype=np.int64) + ref_y
    del ref_x, ref_y
    p = paths(c["scale"])[c["loader"].split("_")[0]]
    for f in ([p] if p.is_file() else [q for q in p.rglob("*") if q.is_file()]):
        with open(f, "rb") as fh:       # cache chaud, identique pour tous
            while fh.read(8 * 2**20):
                pass
    if c["loader"] == "parquet":
        import pyarrow.parquet  # noqa: F401  (import hors chronomètre)

    base, hwm0 = rss(), hwm()
    cpu0, t = cpu(), time.perf_counter()
    load, n = make_loader(c["loader"], c["scale"])
    init_s = time.perf_counter() - t
    init_cpu = cpu() - cpu0
    peak = ram_init = rss() - base
    if hwm() > hwm0:            # pic transitoire pendant le chargement (ex. Parquet)
        peak = max(peak, hwm() - base)
    assert n == n0 * c["scale"], f"{n} images chargées au lieu de {n0 * c['scale']}"

    epochs = batches(c["scenario"], n, c["batch"], c["limit"], c["seed"])
    w, b = np.zeros((PIX, 10), np.float32), np.zeros(10, np.float32)
    read_s = train_s = read_cpu = 0.0
    epoch_times, images, nb = [], 0, 0
    for epoch in epochs:
        e = 0.0
        for idx in epoch:
            c0, t = cpu(), time.perf_counter()
            x, y = load(idx)
            x = np.array(x)                          # copie réelle
            got = int(x.sum(dtype=np.int64)) + int(y.sum(dtype=np.int64))  # chaque valeur est lue
            dt = time.perf_counter() - t
            read_cpu += cpu() - c0
            e += dt
            if got != int(ref_sum[idx % n0].sum()):  # contrôle hors chronomètre
                raise ValueError("données lues différentes de l'original")
            t = time.perf_counter()                  # un pas de régression softmax
            xf = x.reshape(len(idx), -1).astype(np.float32) / 255
            z = xf @ w + b
            z = np.exp(z - z.max(1, keepdims=True))
            z /= z.sum(1, keepdims=True)
            z[np.arange(len(idx)), y] -= 1
            w -= 0.1 * (xf.T @ z) / len(idx)
            b -= 0.1 * z.mean(0)
            train_s += time.perf_counter() - t
            images += len(idx)
            nb += 1
            peak = max(peak, rss() - base)
        epoch_times.append(e)
        read_s += e

    print("RESULT:" + json.dumps({
        "n_images": n, "init_s": init_s, "read_s": read_s, "total_s": init_s + read_s,
        "train_s": train_s, "cpu_s": init_cpu + read_cpu,
        "throughput_img_s": images / read_s, "images_lues": images, "n_batches": nb,
        "epoch1_s": epoch_times[0], "epoch_last_s": epoch_times[-1],
        "ram_init_mb": ram_init, "ram_peak_mb": peak,
    }))
# ---------------------------------------------------------------- rapport
def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = pd.read_csv(OUT / "mesures_brutes.csv")
    keys = ["loader", "scenario", "scale"]
    metrics = ["init_s", "read_s", "total_s", "train_s", "cpu_s", "throughput_img_s",
               "ram_init_mb", "ram_peak_mb", "file_mb"]
    s = runs.groupby(keys)[metrics].agg(["median", "min", "max"])
    s.columns = ["_".join(c) for c in s.columns]
    s["n_runs"] = runs.groupby(keys).size()
    s["instable"] = s["total_s_max"] > 1.5 * s["total_s_min"]
    s = s.reset_index()
    s.to_csv(OUT / "resume.csv", index=False)  # unique source des tableaux ET des graphiques
    for metric in ["init_s", "total_s", "train_s", "cpu_s", "throughput_img_s",
                   "ram_peak_mb", "file_mb"]:
        table = s.pivot_table(index=["scenario", "scale"], columns="loader", values=f"{metric}_median")
        table.to_csv(OUT / f"tableau_{metric}.csv")
        scen = [x for x in SCENARIOS if x in set(s.scenario)]
        fig, axes = plt.subplots(1, len(scen), figsize=(4 * len(scen), 4), sharey=True, squeeze=False)
        for ax, sc in zip(axes[0], scen):
            for name in LOADERS:
                d = s[(s.scenario == sc) & (s.loader == name)].sort_values("scale")
                med = d[f"{metric}_median"]
                ax.errorbar(d.scale, med, yerr=[med - d[f"{metric}_min"], d[f"{metric}_max"] - med],
                            marker="o", capsize=3, label=name)
            ax.set(title=sc, xlabel="scale", yscale="symlog")
        axes[0][0].set_ylabel(metric)
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=5)
        fig.suptitle(f"{metric} : 4 formats, 5 loaders (médiane, min-max)")
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(OUT / f"fig_{metric}.png", dpi=140)
        plt.close(fig)
    print(f"Rapport écrit dans {OUT} | configurations instables : {int(s.instable.sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-batches", type=int, default=None,
                    help="batchs par époque (0 = tout). Défaut : tout au scale 1, 60 au-delà")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(json.loads(a.worker))
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        return report()
    n0 = len(np.load(ROOT / "data/raw/y_train.npy"))
    sizes = {}
    for k in a.scales:
        print(f"Préparation et vérification du scale {k}", flush=True)
        prepare(k)
        sizes[k] = check_data(k, n0)
        print("  tailles (Mio) :", {key: round(v, 1) for key, v in sizes[k].items()})
    rows = []
    for run in range(1, a.runs + 1):
        configs = [(k, l, s) for k in a.scales for l in LOADERS for s in SCENARIOS]
        random.Random(run).shuffle(configs)
        for i, (k, name, sc) in enumerate(configs, 1):
            limit = a.max_batches if a.max_batches is not None else (0 if k == 1 else 60)
            cfg = dict(scale=k, loader=name, scenario=sc, batch=a.batch, limit=limit, seed=SEED + run)
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(cfg)],
                               capture_output=True, text=True)
            line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT:")), None)
            print(f"run {run} [{i}/{len(configs)}] x{k} {name} {sc} {'OK' if line else 'ÉCHEC'}", flush=True)
            if not line:
                print(r.stderr[-800:])
                continue
            rows.append({"run": run, **cfg, "file_mb": sizes[k][name.split("_")[0]],
                         **json.loads(line[7:])})
            pd.DataFrame(rows).to_csv(OUT / "mesures_brutes.csv", index=False)
    report()


if __name__ == "__main__":
    main()
