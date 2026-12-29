# Big Data : stockage et chargement adaptatifs de Fashion-MNIST

Étude comparative de quatre façons de **stocker** et de **charger** le même jeu de données (Fashion-MNIST, 60 000 images d'entraînement) : **CSV**, **Parquet**, **Binary (shards)** et **Memory Mapping (Mmap)**.

> **Question de recherche :** quelle méthode de stockage et de chargement est la plus performante pour Fashion-MNIST, et pourquoi ?

**Réponse en une phrase :** **Mmap** offre le meilleur compromis global : démarrage de quelques millisecondes à toutes les échelles, aucun pic de RAM et temps total (démarrage + lecture) le plus bas dans tous les scénarios testés jusqu'à 10 époques. CSV et Parquet lisent plus vite une fois chargés, mais leur démarrage et leur pic de RAM croissent avec le volume (55 s et 1,9 Gio pour le CSV, 15 s et 6,3 Gio pour Parquet à ×10). Le Binary en shards n'est compétitif qu'en lecture séquentielle : en accès mélangé, avec des shards de taille fixe, le coût d'une époque croît presque comme le carré du volume. Détails dans la [section Résultats](#4-résultats-et-conclusion).

---

## Sommaire

1. [Contexte et données](#1-contexte-et-données)
2. [Organisation du travail et contributions](#2-organisation-du-travail-et-contributions)
3. [Les trois parties du projet](#3-les-trois-parties-du-projet)
4. [Résultats et conclusion](#4-résultats-et-conclusion)
5. [Limites des expérimentations](#5-limites-des-expérimentations)
6. [Structure du dépôt](#6-structure-du-dépôt)
7. [Installation et reproduction](#7-installation-et-reproduction)

---

## 1. Contexte et données

| Élément | Valeur |
|---|---|
| Jeu de données | Fashion-MNIST (téléchargé avec Keras) |
| Images d'entraînement | 60 000 |
| Taille d'une image | 28 × 28 pixels (784 valeurs), entiers de 0 à 255 (`uint8`) |
| Labels | 1 par image, 10 classes de vêtements (`uint8`) |
| Valeurs manquantes | aucune |

Les quatre représentations contiennent **exactement les mêmes données** (vérifié par comparaison avec les tableaux d'origine, voir parties 1, 2 et 3).

| Format | Loader | Données lues |
|---|---|---|
| CSV | `CSVLoader` | `data/canonical/fashion_mnist.csv` : une ligne par image, colonnes `pixel_0` à `pixel_783`, puis `label` |
| Parquet | `ParquetLoader` | dossier `data/parquet/` (écrit par Spark) |
| Binary | `BinaryLoader` | 10 shards de 6 000 images (`train_images_XXX.bin`, `train_labels_XXX.bin`) et un `manifest.json` dans `data/binary_shard/` |
| Mmap | `MmapLoader` | `x_train.npy` et `y_train.npy` dans `data/mmap/`, lus par mappage mémoire |

Les loaders ont la même interface : `load_batch(indices)` renvoie `(images, labels)`, avec des images de forme `(n, 28, 28)` et des labels de forme `(n,)`, tous deux en `uint8`.

> **Unités.** La partie 1 exprime les tailles en Mo (10⁶ octets) ; la partie 3 en Mio (2²⁰ octets). Exemple : le CSV pèse 133,0 Mo, soit 126,9 Mio.

---

## 2. Organisation du travail et contributions

| Partie | Responsable | Contenu |
|---|---|---|
| **1. Préparation et stockage** | _[à compléter]_ | téléchargement et exploration du dataset, CSV canonique, conversion CSV → Parquet avec PySpark, vérification |
| **2. Représentations et loaders** | _[à compléter]_ | Binary shards, Mmap, les 4 loaders, tests des loaders, premier benchmark |
| **3. Benchmark global, analyse et visualisation** | **Fatima Labreche** ([@LabrecheFatima](https://github.com/LabrecheFatima)) | script de benchmark, six scénarios d'accès, mesures brutes, tableaux et graphiques, interprétation, limites, conclusion et recommandations |

---

## 3. Les trois parties du projet

### Partie 1 : préparation des données

**Notebook :** `notebooks/bigdataproject.ipynb` · **Scripts :** `download_dataset.py`, `inspect_dataset.py`, `create_canonical.py`, `spark_parquet.py`, `check_parquet.py`

1. **Téléchargement** avec Keras, sauvegarde en `data/raw/*.npy` (train et test).
2. **Exploration** : formes `(60000, 28, 28)` et `(60000,)`, types `uint8`, pixels entre 0 et 255, aucune valeur manquante, 10 classes.
3. **Dataset canonique** : images aplaties dans `fashion_mnist.csv` (60 000 lignes, 785 colonnes), source unique de toutes les conversions. Le fichier est suivi par **Git LFS** (voir `.gitattributes`).
4. **Conversion CSV → Parquet avec PySpark** (Spark 3.5.3, mode local `local[*]`, 3 essais).
5. **Vérification** : les données Parquet sont identiques au CSV et aux `.npy` d'origine.

| Résultat | Valeur |
|---|---|
| Taille du CSV | 133,0 Mo |
| Taille du Parquet | 40,6 Mo (4 fichiers) |
| Temps de conversion (médiane de 3 essais) | 28,1 s (min 25,3 s, max 38,7 s) |
| Données identiques au CSV et aux `.npy` | oui |

### Partie 2 : Binary, Mmap, loaders et tests

**Notebooks :** `notebooks/partie2_binary_mmap.ipynb`, `notebooks/Loaders/` (un notebook par loader), `notebooks/Test_Loaders/` · **Scripts :** `check_interfaces.py`, `benchmark_loaders.py`, `analyze_results.py`

1. **Binary shards** : les 60 000 images sont découpées en 10 shards de 6 000 images (un fichier d'images et un fichier de labels par shard). Un `manifest.json` décrit le dataset. Conversion en 0,145 s.
2. **Mmap** : copie des `.npy` dans `data/mmap/` (0,070 s), ouverts ensuite avec `np.load(..., mmap_mode="r")`.
3. **Validation** : chaque shard et les fichiers Mmap sont identiques aux données d'origine.
4. **Quatre loaders** :

| Loader | Principe |
|---|---|
| `CSVLoader` | lit le CSV avec pandas, garde les images en mémoire sous forme de tableau NumPy `uint8` |
| `ParquetLoader` | lit le Parquet avec pandas et PyArrow, convertit en `uint8` et libère le DataFrame |
| `BinaryLoader` | retrouve le shard d'une image, relit le shard entier et en extrait l'image |
| `MmapLoader` | associe les fichiers `.npy` à la mémoire, copie seulement les images demandées |

5. **Tests des loaders** : mêmes indices pour tous, vérification des formes, des types, de la correspondance image–label et de l'identité avec les données d'origine (`check_interfaces.py`).
6. **Premier benchmark** : 3 runs, médiane et min–max (`results/run1.csv` à `run3.csv`, `summary_median.csv`, `summary_range.csv`).

### Partie 3 : benchmark global, analyse et visualisation

**Notebook :** `notebooks/partie3_benchmark_analyse.ipynb` · **Script :** `scripts/benchmark.py` (même code que le notebook) · **Résultats :** `results/partie3/`

Le notebook est **autonome** : il contient les loaders, vérifie leurs résultats, lance les mesures, produit tableaux et graphiques et rédige l'interprétation, les limites et la conclusion.

- **Cinq variantes comparées :** CSV, Parquet, Binary naïf (celui de la partie 2), **Binary ciblé** (variante ajoutée : lit seulement les octets des images demandées au lieu de relire le shard entier) et Mmap.
- **Six scénarios d'accès** (batchs de 256 images pour les époques) :

| Scénario | Définition |
|---|---|
| Séquentiel | batchs d'images consécutives, dans l'ordre |
| Aléatoire | indices éparpillés, batchs de 32, 100, 256 et 1 024 images |
| Batchs mélangés | batchs de 256 images consécutives, visités dans un ordre aléatoire (mélange par blocs) |
| Images mélangées | permutation de toutes les images, comme `shuffle=True` |
| Époques répétées | la même époque relue 3 fois d'affilée par le même loader |
| Accès mixte | un batch sur deux suit l'ordre séquentiel, l'autre est tiré au hasard |

- **Protocole :** un processus Python séparé par mesure (RAM non faussée), cache à chaud (fichiers préchauffés), mêmes indices et même graine pour tous, ordre des loaders mélangé à chaque run, **5 runs** (médiane, min et max, aucune valeur supprimée), 30 mesures par taille de batch.
- **Lecture réellement effectuée :** chaque batch est parcouru en entier dans le temps mesuré (somme de contrôle), puis comparé aux données d'origine. Les loaders vérifient aussi qu'ils chargent bien le bon nombre d'images.
- **Contrôles :** état de la machine avant chaque série (`conditions_mesure.json`), nombre d'images et taille de chaque fichier agrandi (`controle_fichiers_scalabilite.csv`), cohérence tableaux/graphiques (mêmes fichiers de mesures, figures régénérées), table des configurations instables.
- **Critères mesurés :**

| Critère | Mesure |
|---|---|
| Temps de chargement | temps de construction du loader ; temps **total** = démarrage + lecture |
| Mémoire RAM | RSS après démarrage, pic au démarrage, RSS après une époque |
| CPU et débit | part de temps processeur (indicative), images lues par seconde |
| Taille des fichiers | taille sur disque de chaque format |
| Temps de lecture | par batch (32 à 1 024 images) et par époque, dans les six scénarios |
| Scalabilité | dataset répété ×1, ×2, ×5, ×10 (jusqu'à 600 000 images) |

---

## 4. Résultats et conclusion

Machine : Windows 11, 16 Go de RAM (15,7 Go utilisables), SSD NVMe 512 Go, 4 cœurs physiques (8 logiques). Valeurs : médiane de 5 runs. **La machine n'était pas au repos pendant les mesures** (voir limite 4) : les petits écarts ne sont pas interprétables.

### 4.1 Résultats principaux (60 000 images)

| Méthode | Taille (Mio) | Démarrage | RAM après démarrage (Mio) | Pic de RAM (Mio) | Batch de 100 images aléatoires | Batch de 100 images consécutives |
|---|---:|---:|---:|---:|---:|---:|
| CSV | 126,9 | 6,49 s | 162,6 | 207 | 0,045 ms | 0,032 ms |
| Parquet | 38,7 | 1,46 s | 66,1 | 674 | 0,057 ms | 0,046 ms |
| Binary naïf | 44,9 | 2 ms | ≈ 0 | ≈ 0 | 48,9 ms | 5,2 ms |
| Binary ciblé | 44,9 | 1 ms | ≈ 0 | ≈ 0 | 9,4 ms | 0,80 ms |
| **Mmap** | 44,9 | 10 ms | ≈ 0 | ≈ 0 | 0,104 ms | 0,080 ms |

### 4.2 Scénarios d'accès : une époque de 60 000 images (secondes)

| Méthode | Séquentiel | Batchs mélangés | Images mélangées | Accès mixte | Mélangé ÷ séquentiel |
|---|---:|---:|---:|---:|---:|
| CSV | 0,017 | 0,015 | 0,029 | 0,020 | 1,7 |
| Parquet | 0,022 | 0,022 | 0,042 | 0,030 | 1,9 |
| Mmap | 0,039 | 0,037 | 0,108 | 0,052 | 2,8 |
| Binary ciblé | 0,280 | 0,264 | 4,43 | 1,50 | 15,8 |
| Binary naïf | 0,895 | 0,986 | 12,4 | 6,65 | 13,8 |

- Pour Binary, mélanger l'**ordre des blocs** ne coûte presque rien ; mélanger les **images** multiplie le temps par 14 à 16 (chaque image tirée au hasard ouvre un shard différent).
- **Époques répétées :** CSV, Parquet et Binary naïf restent stables (rapports 0,95 à 1,06) ; Mmap devient 2 fois plus rapide dès la 2e époque, car la 1re paie le premier accès aux pages du fichier (premiers batchs 6 à 11 fois plus lents).

### 4.3 Temps total : démarrage + lecture (60 000 images)

| Méthode | 1 époque séquentielle | 1 époque mélangée | 10 époques mélangées |
|---|---:|---:|---:|
| **Mmap** | **0,048 s** | **0,116 s** | **1,09 s** |
| Binary ciblé | 0,28 s | 4,4 s | 44 s |
| Binary naïf | 0,90 s | 12,4 s | 124 s |
| Parquet | 1,48 s | 1,50 s | 1,87 s |
| CSV | 6,50 s | 6,51 s | 6,85 s |

Le démarrage de Binary et de Mmap est presque nul parce que ces loaders sont paresseux : les données sont lues à chaque batch (vérifié par somme de contrôle sur 449 292 images par run). Comparer les formats sur le seul démarrage serait donc trompeur. CSV et Parquet ne rattrapent Mmap qu'en lecture mélangée et après environ 82 et 22 époques.

![Scénarios d'accès](results/partie3/figures/fig7_scenarios_acces.png)

![Taille des fichiers](results/partie3/figures/fig1_taille_fichiers.png)

### 4.4 Scalabilité (×1 à ×10, jusqu'à 600 000 images)

Médianes de 5 runs entrelacés. Les scénarios « images mélangées », « mixte » et « répétées » de Binary sont estimés (60 batchs × nombre de batchs) ; le séquentiel est mesuré en entier.

| Méthode | Démarrage ×1 → ×10 | Pic de RAM à ×10 | Séquentiel à ×10 | Images mélangées à ×10 | Exposant *b* (images mélangées) |
|---|---|---|---:|---:|---:|
| CSV | 6,7 s → 55 s | 1,87 Gio | 0,21 s | 0,35 s | 1,13 |
| Parquet | 1,5 s → 14,9 s | 6,3 Gio (≈ 40 % de la RAM) | 0,22 s | 0,41 s | 1,07 |
| Binary naïf | ≈ 0 | ≈ 0 | 9,6 s | ≈ 18 min (estimée) | 1,89 |
| Binary ciblé | ≈ 0 | ≈ 0 | 2,6 s | ≈ 3 min (estimée) | 1,68 |
| Mmap | 6 ms → 6 ms | ≈ 0 | 0,20 s | 0,86 s | 0,93 |

- Le démarrage et le pic de RAM de CSV et de Parquet sont proportionnels au volume (exposant ≈ 0,93 à 1,00).
- Binary : le séquentiel est linéaire (*b* ≈ 0,96) ; le mélangé est presque quadratique (*b* ≈ 1,7 à 1,9) car les shards gardent 6 000 images et un batch aléatoire en touche de plus en plus (≈ 10, 20, 43 puis 63 shards pour 100 images de ×1 à ×10).
- La RAM de Mmap après une époque croît avec le volume lu (45 → 455 Mio), mais ce sont des pages du fichier, récupérables par le système, sans pic au démarrage.
- Fichiers agrandis contrôlés : 600 000 images dans chaque format à ×10, tailles proportionnelles (CSV : 1 268 Mio = 10,0 × le fichier ×1).

![Scalabilité](results/partie3/figures/fig6_scalabilite.png)

![Scénarios selon la taille du dataset](results/partie3/figures/fig8_scenarios_scalabilite.png)

### 4.5 Interprétation

- **CSV** : le texte doit être analysé champ par champ (47 millions de valeurs) et le fichier fait 2,8 fois la taille des données. Très lent au démarrage, très rapide ensuite, car tout est en mémoire.
- **Parquet** : très compact (colonnes compressées), mais il faut décompresser et reconstruire les images ligne par ligne ; les pixels sont stockés en entiers 32 bits, d'où un pic de RAM d'environ 15 fois les données.
- **Binary naïf** : bon format, mauvaise lecture : chaque shard touché est relu en entier à chaque batch.
- **Binary ciblé** : en ne lisant que les octets utiles, le temps par batch est divisé par 5 à 6. La lenteur du Binary venait donc surtout de la manière de le lire, pas du format. Il reste lent en accès aléatoire, mais sans démarrage ni RAM : une seule passe séquentielle sur Binary est plus rapide qu'un démarrage de Parquet ou de CSV.
- **Mmap** : rien n'est chargé au démarrage ; le système apporte les pages à la demande. Le batch aléatoire est plus lent que le CSV en mémoire (0,104 ms contre 0,045 ms), mais il n'y a ni démarrage, ni pic de RAM.

| Méthode | Avantages | Inconvénients | Cas d'usage |
|---|---|---|---|
| CSV | lisible partout ; lecture la plus rapide une fois chargé | volumineux, démarrage lent, tout en RAM | échange de petits jeux de données |
| Parquet | le plus compact ; typé ; écosystème Spark | pic de RAM élevé ; tout en RAM | stockage et analyse (Spark) |
| Binary (shards) | taille minimale ; se découpe et se distribue | très lent en accès aléatoire avec ce loader | lecture séquentielle ou par blocs, gros datasets distribués |
| Mmap | démarrage immédiat ; RAM maîtrisée ; accès direct | fichier local ; dépend du cache du système ; 1re époque plus lente | entraînement avec mélange ; dataset plus grand que la RAM |

### 4.6 Conclusion et recommandations

| Situation | Recommandation |
|---|---|
| Entraînement avec mélange à chaque époque | **Mmap** |
| Très nombreuses époques (plus de 80 environ) sur un dataset qui tient en RAM | CSV ou Parquet chargé en mémoire |
| Une seule passe séquentielle, ou lecture par blocs | Mmap, sinon Binary |
| Accès aléatoire image par image | éviter Binary par shards avec ce loader |
| Stockage, échange et analyse Big Data (Spark) | **Parquet** ; CSV seulement pour la lisibilité |
| Mémoire limitée | Mmap ou Binary ; Parquet avec précaution (pic de 15 fois les données) |

**Leçon principale :** le choix du format compte moins que la manière de le lire et que l'ordre d'accès. Un format est performant quand son mode d'accès correspond à l'usage, et il faut comparer le **temps total** et la **RAM maximale**, pas un indicateur isolé.

---

## 5. Limites des expérimentations

1. **Dataset petit devant la RAM** : même à ×10 (≈ 450 Mio), tout tient en mémoire. L'avantage de Mmap sur un dataset *plus grand que la RAM* n'est pas observé.
2. **Mesures à chaud sur SSD NVMe** : on mesure le coût logiciel, pas la vitesse du disque. La lecture à froid n'a pas été mesurée.
3. **Mémoire sous Windows** : on mesure le RSS ; la « RAM privée » est égale à la RAM totale. Les 45 Mio de Mmap après une époque sont des pages du fichier, récupérables.
4. **Conditions de mesure non idéales** : le contrôle avant les mesures a signalé un processeur déjà occupé (13 % puis 36 %), 4,5 Gio de RAM libre et des applications actives (éditeur de code, antivirus). Résultat : 26 configurations sur 32 (benchmark principal) et 42 sur 69 (scalabilité) varient d'un facteur 1,5 ou plus entre runs. Les conclusions reposent sur des écarts de ×10 à ×1 000 ; les écarts inférieurs à ×2 ne sont pas interprétables. Aucune valeur n'a été supprimée.
5. **Scalabilité simulée** : les jeux ×2 à ×10 répètent les mêmes images. L'époque de Binary pour les scénarios mélangé, mixte et répété est estimée à partir de 60 batchs (ordre de grandeur). À ×10, le pic de Parquet (6,3 Gio) dépasse la RAM libre mesurée (4,6 Gio) : son démarrage à ×10 est peut-être surestimé.
6. **On compare des formats et leurs loaders** : le Binary ciblé est une variante écrite pour cette étude, non optimisée ; avec des shards plus gros ou des indices regroupés par shard, les résultats de Binary changeraient beaucoup.
7. **Définition des scénarios** : « batchs mélangés » est un mélange par blocs de 256 images ; « accès mixte » alterne au hasard (probabilité 0,5) suite séquentielle et batch aléatoire.
8. **Lecture forcée et CPU** : la somme de contrôle ajoute le même petit coût à tous les loaders ; le temps processeur a une résolution d'environ 15 ms sous Windows (valeurs indicatives).
9. **Un seul fil d'exécution, pas d'entraînement** : ni lecture parallèle ni `DataLoader` ; le temps d'entraînement d'un modèle et le coût de conversion des formats ne sont pas mesurés.

Le détail et les chiffres exacts figurent dans la section 10 du notebook de la partie 3.

---

## 6. Structure du dépôt

```text
bigdata-adaptive-data/
├── data/
│   ├── raw/                  # x_train.npy, y_train.npy, x_test.npy, y_test.npy
│   ├── canonical/            # fashion_mnist.csv (Git LFS)
│   ├── parquet/              # fichiers Parquet (conversion PySpark)
│   ├── binary_shard/         # 10 shards .bin + manifest.json
│   └── mmap/                 # x_train.npy, y_train.npy
├── notebooks/
│   ├── bigdataproject.ipynb             # Partie 1 : préparation des données
│   ├── partie2_binary_mmap.ipynb        # Partie 2 : Binary shards et Mmap
│   ├── partie3_benchmark_analyse.ipynb  # Partie 3 : benchmark, analyse, conclusion
│   ├── Loaders/                         # CSV_Loader, Parquet_Loader, Binary_Loader, Mmap_Loader
│   └── Test_Loaders/                    # tests des loaders
├── scripts/
│   ├── download_dataset.py   # téléchargement (Keras) -> data/raw
│   ├── inspect_dataset.py    # dimensions, types, tailles des .npy
│   ├── create_canonical.py   # CSV canonique
│   ├── spark_parquet.py      # conversion CSV -> Parquet (PySpark)
│   ├── check_parquet.py      # vérifie CSV == Parquet
│   ├── check_interfaces.py   # compare l'interface et les valeurs des loaders
│   ├── benchmark_loaders.py  # premier benchmark (partie 2)
│   ├── analyze_results.py    # médiane, min-max et graphiques du premier benchmark
│   └── benchmark.py          # benchmark global de la partie 3 (même code que le notebook)
├── results/
│   ├── run1.csv, run2.csv, run3.csv, summary_median.csv, summary_range.csv   # partie 2
│   └── partie3/
│       ├── mesures_brutes_principal.jsonl      # une ligne JSON par mesure (60 000 images)
│       ├── mesures_brutes_scalabilite.jsonl    # idem pour ×1 à ×10
│       ├── runs_benchmark.csv                  # 5 runs du benchmark principal
│       ├── runs_scalabilite.csv                # 5 runs de scalabilité
│       ├── resultats_unifies.csv               # les deux séries, mêmes colonnes
│       ├── dictionnaire_colonnes.md            # définition de chaque colonne
│       ├── controle_fichiers_scalabilite.csv   # lignes et tailles des jeux agrandis
│       ├── conditions_mesure.json              # charge de la machine avant les mesures
│       └── figures/                            # fig1 à fig8 (PNG)
├── .gitattributes            # Git LFS
├── .gitignore
└── README.md
```

---

## 7. Installation et reproduction

**Prérequis :** Python 3.13 (testé), Git et Git LFS. Java 17 ou 21 n'est nécessaire que pour régénérer le Parquet avec Spark ; sous Windows, Spark demande aussi `winutils.exe` (variable `HADOOP_HOME`). Le dossier `data/parquet` est déjà dans le dépôt : ce n'est pas nécessaire pour utiliser le projet.

```bash
git clone https://github.com/lynaboumahdi/bigdata-adaptive-data.git
cd bigdata-adaptive-data
git lfs pull                       # récupère le CSV canonique (Git LFS)
python -m venv venv
source venv/Scripts/activate       # Windows (Git Bash). Linux/Mac : source venv/bin/activate
pip install -r requirements.txt    # sinon : pip install numpy pandas "pyarrow<26" psutil matplotlib pyspark tensorflow jupyter
```

`tensorflow` ne sert qu'au téléchargement du dataset ; `pyspark` à la conversion en Parquet.

**Préparer les données** (depuis la racine du projet, dans cet ordre) :

| Étape | Commande | Résultat |
|---|---|---|
| 1 | `python scripts/download_dataset.py` | `data/raw/*.npy` |
| 2 | `python scripts/inspect_dataset.py` | dimensions et types (60000 × 28 × 28, `uint8`) |
| 3 | `mkdir -p data/canonical` puis `python scripts/create_canonical.py` | `data/canonical/fashion_mnist.csv` |
| 4 | `python scripts/spark_parquet.py` | `data/parquet` (Spark) |
| 5 | `python scripts/create_mmap.py` | `data/mmap` |
| 6 | `python data/binary_shard/create_binary_shards.py` | shards `.bin` et `manifest.json` |
| 7 | `python scripts/validate_binary_shards.py` | vérifie les shards contre les données d'origine |

**Vérifier les loaders :**

```bash
python scripts/test_all_loaders.py      # les 4 loaders renvoient les mêmes images et labels
python scripts/check_interfaces.py      # formes, types, indices invalides
```

**Premier benchmark (partie 2) :**

```bash
python scripts/benchmark_loaders.py
cp results/benchmark_results.csv results/run1.csv    # refaire pour run2.csv et run3.csv
python scripts/analyze_results.py
```

**Benchmark global (partie 3) :**

```bash
python scripts/benchmark.py            # complet ; ajouter --quick pour une version réduite de test
```

ou ouvrir `notebooks/partie3_benchmark_analyse.ipynb` et choisir *Run All* (lancé depuis le dépôt : il retrouve la racine du projet tout seul). Prévoir **environ une heure** en mode complet (≈ 8 min pour le benchmark principal, le reste pour la scalabilité, qui génère puis supprime des jeux ×2, ×5 et ×10 : prévoir **6 Go d'espace disque libre**). Pour des mesures fiables : fermer les autres applications et suspendre l'antivirus pendant l'exécution ; le notebook affiche « ATTENTION » si la machine n'est pas au repos. `QUICK = True` dans le notebook donne une version réduite.

> Les valeurs de ce README proviennent de l'exécution de référence du notebook de la partie 3. Elles varieront si le benchmark est relancé (voir les limites).
