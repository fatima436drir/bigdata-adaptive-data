import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq


MASK64 = (1 << 64) - 1


def touch(x, y):
    a = np.ascontiguousarray(x).reshape(-1)
    s = int(a.view(np.uint64).sum(dtype=np.uint64))
    t = int(np.asarray(y).sum(dtype=np.uint64))
    return (s + t) & MASK64



class CSVLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.data = pd.read_csv(file_path, dtype=np.uint8)
        self.images = np.ascontiguousarray(self.data.drop(columns=["label"]).to_numpy())
        self.labels = self.data["label"].to_numpy()
        print("CSV Loader initialisé !")
        print("Nombre d'images : ", len(self.images))

    def load_batch(self, indices):
        x_batch = self.images[indices]
        x_batch = x_batch.reshape(-1, 28, 28)
        y_batch = self.labels[indices]
        return x_batch, y_batch



class ParquetLoader:
    def __init__(self, file_path):
        data = pd.read_parquet(file_path)

        # on garde seulement des tableaux uint8 (comme Binary et Mmap)
        self.images = np.ascontiguousarray(data.drop(columns=["label"]).to_numpy(dtype=np.uint8))
        self.labels = data["label"].to_numpy(dtype=np.uint8)

        # on libère le DataFrame et la mémoire tampon de pyarrow
        del data
        pa.default_memory_pool().release_unused()

        print("Parquet Loader initialisé ! ")
        print("nombres d'images : ", len(self.images))

    def load_batch(self, indices):
        x_batch = self.images[indices]
        x_batch = x_batch.reshape(-1, 28, 28)
        y_batch = self.labels[indices]
        return x_batch, y_batch



class BinaryLoaderNaif:
    # Version de la partie 2 : à chaque batch, chaque shard touché est relu en entier.
    def __init__(self, data_dir, shard_size=6000):
        self.data_dir = Path(data_dir)
        self.shard_size = shard_size
        # nombre d'images déduit de la taille des fichiers (784 octets par image), sans les lire
        self.num_images = sum(f.stat().st_size for f in self.data_dir.glob("train_images_*.bin")) // (28 * 28)

        print("Binary Loader initialisé !")
        print("Nombre d'images : ", self.num_images)
        print("Taille du shard : ", self.shard_size)

    def get_shard_info(self, index):
        shard_index = index // self.shard_size
        local_index = index % self.shard_size
        return shard_index, local_index

    def load_shard(self, shard_index):
        image_path = self.data_dir / f"train_images_{shard_index:03d}.bin"
        label_path = self.data_dir / f"train_labels_{shard_index:03d}.bin"

        images = np.fromfile(image_path, dtype=np.uint8)
        labels = np.fromfile(label_path, dtype=np.uint8)
        images = images.reshape(-1, 28, 28)

        return images, labels

    def load_batch(self, indices):
        indices = np.asarray(indices, dtype=np.int64)

        x_batch = np.empty((len(indices), 28, 28), dtype=np.uint8)
        y_batch = np.empty(len(indices), dtype=np.uint8)

        loaded_shards = {}

        for output_position, index in enumerate(indices):
            shard_index, local_index = self.get_shard_info(int(index))
            if shard_index not in loaded_shards:
                loaded_shards[shard_index] = self.load_shard(shard_index)
            images, labels = loaded_shards[shard_index]

            x_batch[output_position] = images[local_index]
            y_batch[output_position] = labels[local_index]

        return x_batch, y_batch



class BinaryLoaderCible:
    # Même fichiers .bin, mais on ne lit que les octets des images demandées (seek + readinto).
    # Les images consécutives d'un même shard sont lues en une seule opération.
    IMAGE_BYTES = 28 * 28

    def __init__(self, data_dir, shard_size=None):
        self.data_dir = Path(data_dir)
        manifest = self.data_dir / "manifest.json"
        if manifest.exists():
            info = json.loads(manifest.read_text(encoding="utf-8"))
            self.shard_size = int(info["shard_size"])
            self.num_images = int(info["total_samples"])
        else:
            self.shard_size = shard_size or 6000
            total = sum(f.stat().st_size for f in self.data_dir.glob("train_images_*.bin"))
            self.num_images = total // self.IMAGE_BYTES
        print("Binary Loader (lecture ciblée) initialisé !")
        print("Nombre d'images : ", self.num_images)

    def _read_rows(self, path, rows):
        # rows : indices locaux triés et uniques
        out = np.empty((len(rows), self.IMAGE_BYTES), dtype=np.uint8)
        cuts = np.flatnonzero(np.diff(rows) != 1) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [len(rows)]))
        with open(path, "rb", buffering=0) as f:
            for a, b in zip(starts, ends):
                f.seek(int(rows[a]) * self.IMAGE_BYTES)
                if f.readinto(out[a:b]) != (b - a) * self.IMAGE_BYTES:
                    raise IOError(f"Lecture incomplète dans {path.name}")
        return out

    def load_batch(self, indices):
        idx = np.asarray(indices, dtype=np.int64).ravel()
        if idx.size and (idx.min() < 0 or idx.max() >= self.num_images):
            raise IndexError("indice hors limites")

        x_batch = np.empty((len(idx), 28, 28), dtype=np.uint8)
        y_batch = np.empty(len(idx), dtype=np.uint8)

        shard_ids = idx // self.shard_size
        for shard in np.unique(shard_ids):
            pos = np.flatnonzero(shard_ids == shard)
            local = idx[pos] % self.shard_size
            rows, inverse = np.unique(local, return_inverse=True)
            images = self._read_rows(self.data_dir / f"train_images_{int(shard):03d}.bin", rows)
            labels = np.fromfile(self.data_dir / f"train_labels_{int(shard):03d}.bin", dtype=np.uint8)
            x_batch[pos] = images[inverse].reshape(-1, 28, 28)
            y_batch[pos] = labels[rows][inverse]

        return x_batch, y_batch



class MmapLoader:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)

        self.images = np.load(self.data_dir / "x_train.npy", mmap_mode="r")
        self.labels = np.load(self.data_dir / "y_train.npy", mmap_mode="r")

        self.num_images = len(self.images)

        print("Mmap Loader initialisé !")
        print("Nombre d'images : ", self.num_images)

    def load_batch(self, indices):
        x_batch = self.images[indices]
        y_batch = self.labels[indices]
        return x_batch, y_batch



LOADER_CLASSES = {
    "csv": CSVLoader,
    "parquet": ParquetLoader,
    "binary_naif": BinaryLoaderNaif,
    "binary_cible": BinaryLoaderCible,
    "mmap": MmapLoader,
}


def rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def shared_mb():
    return getattr(psutil.Process().memory_info(), "shared", 0) / 2**20


def cpu_s():
    t = psutil.Process().cpu_times()
    return t.user + t.system


def peak_mb():
    # Linux : VmHWM est propre au processus (ru_maxrss serait hérité du notebook parent)
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 1024 if sys.platform != "darwin" else v / 2**20
    except ImportError:
        return getattr(psutil.Process().memory_info(), "peak_wset", 0) / 2**20


def prewarm(path):
    p = Path(path)
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    for f in files:
        with open(f, "rb") as fh:
            while fh.read(8 * 2**20):
                pass


def main():
    cfg = json.loads(sys.stdin.read())
    cls = LOADER_CLASSES[cfg["loader"]]
    n = cfg["n_images"]

    # sommes de contrôle de référence (petits tableaux chargés AVANT la mesure de mémoire)
    ref = np.load(cfg["ref_path"])
    ref_w, ref_l = ref["words"], ref["labels"]
    n0 = len(ref_l)

    def expected(idx):
        j = np.asarray(idx, dtype=np.int64) % n0       # les jeux agrandis répètent le jeu d'origine
        return (int(ref_w[j].sum(dtype=np.uint64)) + int(ref_l[j].sum(dtype=np.uint64))) & MASK64

    prewarm(cfg["path"])
    gc.collect()
    base, base_shared, peak_before = rss_mb(), shared_mb(), peak_mb()

    cpu0 = cpu_s()
    t0 = time.perf_counter()
    loader = cls(cfg["path"])
    init_s = time.perf_counter() - t0
    cpu_init = cpu_s() - cpu0

    rss_init, peak_after = rss_mb(), peak_mb()
    peak_init = peak_after - base if peak_after > peak_before + 1 else max(0.0, rss_init - base)

    # le loader a-t-il bien chargé le bon nombre d'images (donc le bon fichier) ?
    n_loaded = int(getattr(loader, "num_images", None) or len(loader.images))
    if n_loaded != n:
        raise RuntimeError(f"{cfg['loader']} : {n_loaded} images chargées au lieu de {n} (mauvais fichier ?)")

    checked = [0]

    def timed_read(idx):
        t = time.perf_counter()
        x, y = loader.load_batch(idx)
        c = touch(x, y)                       # lecture forcée de toutes les valeurs
        dt = time.perf_counter() - t
        if c != expected(idx):                # vérification hors chronomètre
            raise RuntimeError(f"{cfg['loader']} : valeurs lues différentes des données d'origine")
        checked[0] += len(idx)
        return dt

    def run_pass(batches):
        total = 0.0
        for idx in batches:
            total += timed_read(idx)
        return total

    def timed_pass(batches, limit):
        # temps d'une passe complète ; estimé à partir des `limit` premiers batchs si la passe est trop longue
        sampled = bool(limit) and len(batches) > limit
        todo = batches[:limit] if sampled else batches
        return run_pass(todo) * len(batches) / len(todo), int(sampled)

    res = {
        "loader": cfg["loader"], "init_s": init_s,
        "ram_init_mb": rss_init - base, "peak_init_mb": peak_init,
        "cpu_init_pct": 100.0 * cpu_init / max(init_s, 1e-9), "n_loaded": n_loaded,
        "random_ms": {}, "sequential_ms": {},
    }

    # 1) premier accès, « à froid » : juste après le démarrage, sans aucun échauffement
    rng_cold = np.random.default_rng(cfg["seed"] + 3)
    cold = [timed_read(rng_cold.choice(n, 100, replace=False)) for _ in range(cfg["repeats"])]
    res["first_batch_ms"] = cold[0] * 1000
    res["rand_100_cold"] = statistics.median(cold) * 1000

    # 2) scénarios d'époque (batchs de epoch_batch images)
    eb = cfg.get("epoch_batch")
    if eb:
        limit = cfg.get("epoch_max_batches")
        starts = list(range(0, n, eb))
        nb = len(starts)
        perm = np.random.default_rng(cfg["seed"]).permutation(n)
        shuffled = [perm[i:i + eb] for i in starts]

        cpu0, wall0 = cpu_s(), time.perf_counter()
        # images mélangées = époque 1 (première lecture complète du processus)
        res["epoch_s"], est = timed_pass(shuffled, limit)
        res["epoch_estimated"] = est
        res["ram_epoch_mb"] = rss_mb() - base
        res["ram_epoch_private_mb"] = (rss_mb() - shared_mb()) - (base - base_shared)
        # époques répétées : même permutation, relue d'affilée
        for k in range(2, cfg["rep_epochs"] + 1):
            res[f"ep_rep{k}_s"], _ = timed_pass(shuffled, limit)
        # séquentiel : batchs consécutifs dans l'ordre
        seq = [np.arange(i, min(i + eb, n)) for i in starts]
        res["ep_seq_s"], _ = timed_pass(seq, None)
        # batchs mélangés : mêmes batchs consécutifs, visités dans un ordre aléatoire
        order = np.random.default_rng(cfg["seed"] + 4).permutation(nb)
        res["ep_block_s"], _ = timed_pass([seq[j] for j in order], None)
        # accès mixte : un batch sur deux suit l'ordre séquentiel, les autres sont tirés au hasard
        rng_mx = np.random.default_rng(cfg["seed"] + 1)
        steps = min(nb, limit) if limit else nb
        mixed, ptr = [], 0
        for _ in range(steps):
            if rng_mx.random() < cfg["mixed_p_random"]:
                mixed.append(rng_mx.choice(n, eb, replace=False))
            else:
                mixed.append(seq[ptr % nb])
                ptr += 1
        res["ep_mixed_s"] = run_pass(mixed) * nb / steps
        res["cpu_scen_pct"] = 100.0 * (cpu_s() - cpu0) / (time.perf_counter() - wall0)

    # 3) batchs isolés, aléatoires et séquentiels, de plusieurs tailles
    rng = np.random.default_rng(cfg["seed"] + 2)
    for bs in cfg["batch_sizes"]:
        timed_read(rng.choice(n, bs, replace=False))   # appel d'échauffement, non retenu
        rand_t, seq_t = [], []
        for _ in range(cfg["repeats"]):
            rand_t.append(timed_read(rng.choice(n, bs, replace=False)))
        for _ in range(cfg["repeats"]):
            start = int(rng.integers(0, n - bs + 1))
            seq_t.append(timed_read(np.arange(start, start + bs)))
        res["random_ms"][str(bs)] = statistics.median(rand_t) * 1000
        res["sequential_ms"][str(bs)] = statistics.median(seq_t) * 1000

    res["n_checked"] = checked[0]       # images relues et vérifiées par somme de contrôle
    print("RESULT:" + json.dumps(res))


main()
