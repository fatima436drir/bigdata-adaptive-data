# Dictionnaire des colonnes de `resultats_unifies.csv`

Unité de mémoire : **Mio = 2^20 octets** (1 Mio = 1,048576 Mo). Unité de temps : secondes (`_s`) ou millisecondes (`rand_*`, `seq_*`).

| Colonne | Unité | Définition |
|---|---|---|
| `source` | | `principal` (benchmark de la section 5, 60 000 images) ou `scalabilite` (section 7, jeux répétés ×1, ×2, ×5, ×10) |
| `loader` | | `csv`, `parquet`, `binary_naif`, `binary_cible`, `mmap` |
| `scale` | | facteur de répétition du dataset (1 = 60 000 images) |
| `n_images` | images | nombre d'images du jeu de données mesuré |
| `run` | | numéro du run ; chaque mesure d'un loader est faite dans un processus Python neuf |
| `init_s` | s | temps de construction du loader. **Inclut la lecture complète des données** pour CSV et Parquet ; presque nul pour Binary et Mmap. Ne contient aucune lecture de batch |
| `ram_init_mb` | Mio | mémoire (RSS) **conservée** après le démarrage, relative à l'état avant démarrage |
| `peak_init_mb` | Mio | **pic transitoire** de mémoire pendant le démarrage (ex. Parquet : tableaux 32 bits temporaires). Borne haute, relative à l'état avant démarrage : c'est la mémoire à prévoir pour *pouvoir* démarrer |
| `epoch_s` | s | temps de lecture d'une époque (toutes les images par batchs aléatoires de 256), démarrage exclu |
| `epoch_estimated` | 0/1 | 1 si l'époque est **estimée** (temps moyen de 60 batchs × nombre de batchs) : Binary naïf et ciblé dans la scalabilité ; 0 si lue en entier |
| `ram_epoch_mb` | Mio | mémoire (RSS) après l'époque, relative à l'état avant démarrage. Pour Mmap, inclut les pages du fichier lues (récupérables par le système) |
| `ram_epoch_private_mb` | Mio | sous Windows, **identique** à `ram_epoch_mb` (la mémoire partagée n'est pas exposée) |
| `rand_100` | ms | médiane du temps de `load_batch` pour 100 images aléatoires, **loader déjà initialisé** (données déjà en mémoire pour CSV et Parquet) |
| `seq_100` | ms | idem avec 100 images consécutives |

**Précautions d'utilisation :**
- Ne jamais comparer `rand_100` / `seq_100` sans `init_s`, `peak_init_mb` et `epoch_s` : CSV et Parquet paient leur coût au démarrage, puis lisent depuis la RAM.
- Les temps de moins de 10 ms au démarrage (Binary, Mmap) sont à la limite de la résolution utile.
- Les temps varient d'un run à l'autre : utiliser tous les runs (pas seulement les médianes) et des échelles logarithmiques (pente log-log, section 7.2).
