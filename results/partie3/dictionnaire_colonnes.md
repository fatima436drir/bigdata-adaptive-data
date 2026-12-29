# Dictionnaire des colonnes de `resultats_unifies.csv`

Unité de mémoire : **Mio = 2^20 octets** (1 Mio = 1,048576 Mo). Unité de temps : secondes (`_s`) ou millisecondes (`rand_*`, `seq_*`, `*_ms`).

Toute lecture mesurée **inclut la lecture forcée de toutes les valeurs** du batch (somme de contrôle), vérifiée hors chronomètre contre les données d'origine.

| Colonne | Unité | Définition |
|---|---|---|
| `source` | | `principal` (section 5, 60 000 images) ou `scalabilite` (section 7, jeux répétés ×1, ×2, ×5, ×10) |
| `loader` | | `csv`, `parquet`, `binary_naif`, `binary_cible`, `mmap` |
| `scale` | | facteur de répétition du dataset (1 = 60 000 images) |
| `n_images` | images | nombre d'images du jeu de données mesuré |
| `run` | | numéro du run ; chaque mesure d'un loader est faite dans un processus Python neuf |
| `init_s` | s | temps de construction du loader. **Inclut la lecture complète des données** pour CSV et Parquet ; presque nul pour Binary et Mmap, qui sont paresseux (ils lisent les images à chaque batch). Ne contient aucune lecture de batch |
| `ram_init_mb` | Mio | mémoire (RSS) **conservée** après le démarrage, relative à l'état avant démarrage |
| `peak_init_mb` | Mio | **pic transitoire** de mémoire pendant le démarrage (ex. Parquet : tableaux 32 bits temporaires). Mémoire à prévoir pour *pouvoir* démarrer |
| `cpu_init_pct` | % | temps processeur du processus ÷ durée du démarrage. Indicatif : résolution de l'horloge ≈ 15 ms sous Windows, non significatif pour un démarrage de quelques ms |
| `first_batch_ms` | ms | temps du tout premier batch de 100 images aléatoires, juste après le démarrage |
| `rand_100_cold` | ms | médiane des 30 premiers batchs de 100 images aléatoires, avant tout échauffement |
| `epoch_s` | s | scénario **images mélangées** : une époque (toutes les images, permutation aléatoire, batchs de 256), démarrage exclu. C'est aussi l'**époque 1** des époques répétées |
| `epoch_estimated` | 0/1 | 1 si `epoch_s`, `ep_mixed_s` et les époques répétées sont **estimés** (temps moyen de 60 batchs × nombre de batchs) : Binary naïf et ciblé dans la scalabilité. `ep_seq_s` et `ep_block_s` sont toujours mesurés en entier |
| `ep_seq_s` | s | scénario **séquentiel** : une époque, batchs de 256 images consécutives dans l'ordre |
| `ep_block_s` | s | scénario **batchs mélangés** : les mêmes batchs consécutifs, visités dans un ordre aléatoire |
| `ep_mixed_s` | s | scénario **accès mixte** : un batch sur deux suit l'ordre séquentiel, l'autre est tiré au hasard (équivalent d'une époque) |
| `ep_rep2_s`, `ep_rep3_s` | s | scénario **époques répétées** : la même époque (même permutation que `epoch_s`) relue d'affilée par le même loader |
| `cpu_scen_pct` | % | temps processeur ÷ durée, pendant l'ensemble des scénarios d'époque (indicatif) |
| `ram_epoch_mb` | Mio | mémoire (RSS) après la première époque (`epoch_s`), relative à l'état avant démarrage. Pour Mmap, inclut les pages du fichier lues (récupérables par le système) |
| `ram_epoch_private_mb` | Mio | sous Windows, **identique** à `ram_epoch_mb` (la mémoire partagée n'est pas exposée) |
| `rand_100` | ms | médiane du temps de lecture de 100 images aléatoires, **loader déjà initialisé et échauffé** (données déjà en mémoire pour CSV et Parquet) |
| `seq_100` | ms | idem avec 100 images consécutives |
| `n_loaded` | images | nombre d'images que le loader a chargé ; la mesure s'arrête si ce nombre diffère de `n_images` |
| `n_checked` | images | images relues et vérifiées par somme de contrôle pendant le run (toutes lectures confondues) |
| `thr_seq_imgs`, `thr_shuf_imgs` | images/s | débit = `n_images` ÷ `ep_seq_s`, ÷ `epoch_s` |

**Précautions d'utilisation :**
- Ne jamais comparer `rand_100` / `seq_100` sans `init_s`, `peak_init_mb` et les temps d'époque : CSV et Parquet paient leur coût au démarrage, puis lisent depuis la RAM ; Binary et Mmap font l'inverse.
- Pour comparer les formats, utiliser le **temps total = `init_s` + lecture** (section 5.4).
- Les temps de moins de 10 ms au démarrage (Binary, Mmap) sont à la limite de la résolution utile.
- Les temps varient d'un run à l'autre : utiliser tous les runs (pas seulement les médianes) et des échelles logarithmiques (pente log-log, section 7.2).
