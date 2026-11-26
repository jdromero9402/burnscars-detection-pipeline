"""
dataset.py — Dataset PyTorch para las teselas imagen-máscara de áreas quemadas.

Lee los pares (imagen 7 bandas, máscara binaria) de las carpetas
train/val/test producidas por codigo/4_dataset/teselar_dataset.py, normaliza por banda con las
estadísticas de train (stats.json) y aplica augmentaciones SOLO en train.

Las augmentaciones son geométricas (flips, rot90): seguras para teledetección
multiespectral porque no distorsionan la relación espectral entre bandas. No se
aplican cambios de brillo/color por banda (romperían la física del dNBR).
"""

import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, WeightedRandomSampler


class BurnedAreaDataset(Dataset):
    def __init__(self, data_root, split, stats_path=None, augment=False, excluir=None,
                 incluir=None):
        """
        data_root : carpeta con train/val/test
        split     : "train" | "val" | "test"
        stats_path: ruta a stats.json (def: <data_root>/stats.json)
        augment   : aplica flips/rot90 (solo tiene sentido en train)
        excluir   : nombres de teselas que no se cargan (franja de separación)
        incluir   : si se da, SOLO se cargan estas teselas (subconjunto few-shot);
                    se aplica después de excluir
        """
        self.dir_img = Path(data_root) / split / "images"
        self.dir_msk = Path(data_root) / split / "masks"
        self.augment = augment

        # emparejar por nombre de archivo
        imgs = {p.name for p in self.dir_img.glob("*.tif")}
        msks = {p.name for p in self.dir_msk.glob("*.tif")}
        pares = imgs & msks
        self.n_excluidas = 0
        if excluir:
            excluir = set(excluir)
            ajenas = excluir - pares
            if ajenas:
                raise SystemExit(f"{len(ajenas)} teselas a excluir no están en {self.dir_img} "
                                 f"(ej. {sorted(ajenas)[0]}). ¿Lista de otro dataset o split?")
            self.n_excluidas = len(excluir)
            pares -= excluir
        if incluir is not None:
            incluir = set(incluir)
            ajenas = incluir - pares
            if ajenas:
                raise SystemExit(f"{len(ajenas)} teselas a incluir no están disponibles en "
                                 f"{self.dir_img} (ej. {sorted(ajenas)[0]}): no existen o las "
                                 f"quita la lista de exclusión")
            pares &= incluir
        self.nombres = sorted(pares)
        if not self.nombres:
            raise SystemExit(f"No hay pares en {self.dir_img} / {self.dir_msk}")

        # estadísticas de normalización (de train)
        sp = Path(stats_path) if stats_path else Path(data_root) / "stats.json"
        if not sp.exists():
            raise SystemExit(f"Falta {sp}. Corre stats.py primero.")
        with open(sp, encoding="utf-8") as f:
            st = json.load(f)
        self.mean = np.array(st["mean"], dtype=np.float32).reshape(-1, 1, 1)
        self.std = np.array(st["std"], dtype=np.float32).reshape(-1, 1, 1)

    def __len__(self):
        return len(self.nombres)

    def _augment(self, img, msk):
        # img: (C,H,W)  msk: (H,W)
        if np.random.rand() < 0.5:               # flip horizontal
            img = img[:, :, ::-1].copy()
            msk = msk[:, ::-1].copy()
        if np.random.rand() < 0.5:               # flip vertical
            img = img[:, ::-1, :].copy()
            msk = msk[::-1, :].copy()
        k = np.random.randint(0, 4)              # rot90 * k
        if k:
            img = np.rot90(img, k, axes=(1, 2)).copy()
            msk = np.rot90(msk, k).copy()
        return img, msk

    def __getitem__(self, idx):
        nombre = self.nombres[idx]
        with rasterio.open(self.dir_img / nombre) as src:
            img = src.read().astype(np.float32)          # (C,H,W)
        with rasterio.open(self.dir_msk / nombre) as src:
            msk = src.read(1).astype(np.float32)         # (H,W)

        img = (img - self.mean) / self.std               # z-score por banda
        msk = (msk > 0).astype(np.float32)               # binaria 0/1

        if self.augment:
            img, msk = self._augment(img, msk)

        img_t = torch.from_numpy(img)                    # (C,H,W) float32
        msk_t = torch.from_numpy(msk).unsqueeze(0)       # (1,H,W) float32
        return img_t, msk_t


# Estratos del muestreo ponderado, en hectáreas quemadas por tesela.
# 10 ha es la frontera negativa/quemada del teselado (UMBRAL_QUEMADO); 80 ha es
# donde cortó balancear_dataset.py con 3000 positivas, o sea el límite de las
# "cicatrices pequeñas" que ese balanceo descartaba.
ESTRATOS_HA = (10.0, 80.0)


def pesos_por_estrato(ha_por_tesela, cortes=ESTRATOS_HA):
    """Peso de muestreo por tesela para que cada estrato (negativa, cicatriz
    pequeña, cicatriz grande) se vea con la MISMA frecuencia por época.

    A diferencia de balancear_dataset.py no se descarta ninguna tesela real ni
    se fabrican copias: solo cambia la frecuencia con que se sortea cada una.
    Devuelve (pesos, conteo_por_estrato).
    """
    ha = np.asarray(ha_por_tesela, dtype=np.float64)
    estrato = np.digitize(ha, cortes)          # 0 neg | 1 pequeña | 2 grande
    conteo = np.bincount(estrato, minlength=len(cortes) + 1)
    presentes = int((conteo > 0).sum())
    pesos = 1.0 / (presentes * conteo[estrato])
    return pesos, conteo


def _sampler_ponderado(ds_train, inventario, semilla):
    import csv
    if not Path(inventario).exists():
        raise SystemExit(f"--muestreo ponderado necesita {inventario} "
                         f"(sale de inventario_teselas.py)")
    with open(inventario, encoding="utf-8") as f:
        ha = {r["nombre"]: float(r["ha_quemadas"])
              for r in csv.DictReader(f) if r["split"] == "train"}
    faltan = [n for n in ds_train.nombres if n not in ha]
    if faltan:
        raise SystemExit(f"{len(faltan)} teselas de train no están en {inventario} "
                         f"(ej. {faltan[0]}). ¿Inventario de otro dataset?")
    pesos, conteo = pesos_por_estrato([ha[n] for n in ds_train.nombres])
    print(f"Muestreo ponderado: negativas={conteo[0]}  pequeñas(10-80 ha)={conteo[1]}"
          f"  grandes(>=80 ha)={conteo[2]}  -> misma frecuencia por estrato")
    gen = torch.Generator().manual_seed(semilla)
    return WeightedRandomSampler(torch.as_tensor(pesos, dtype=torch.double),
                                 num_samples=len(ds_train), replacement=True,
                                 generator=gen)


def leer_excluir(ruta):
    """Nombres de teselas de un CSV con columna 'nombre' (franja_separacion.py)
    o de un .txt con un nombre por línea."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise SystemExit(f"No existe la lista de exclusión {ruta}")
    if ruta.suffix.lower() == ".csv":
        import csv
        with open(ruta, encoding="utf-8") as f:
            nombres = [r["nombre"] for r in csv.DictReader(f)]
    else:
        nombres = [l.strip() for l in open(ruta, encoding="utf-8") if l.strip()]
    return {n if n.endswith(".tif") else f"{n}.tif" for n in nombres}


def sampler_epoca_minima(ds_train, batch_size, pasos_min):
    """Sampler para que una época tenga al menos `pasos_min` pasos de `batch_size`.

    Con pocos datos (few-shot) una época son 3 o 4 pasos: la paciencia y la
    evaluación por época pierden sentido. Este sampler repite permutaciones
    completas del train SIN reemplazo hasta llegar a pasos_min * batch_size
    muestras (RandomSampler lo hace así cuando num_samples > len). Devuelve None si
    el train ya da esos pasos o si pasos_min es 0: entonces se usa el shuffle de
    siempre y nada cambia."""
    if not pasos_min or len(ds_train) // batch_size >= pasos_min:
        return None
    return RandomSampler(ds_train, replacement=False, num_samples=pasos_min * batch_size)


def crear_dataloaders(data_root, batch_size, num_workers=2, stats_path=None,
                      muestreo="uniforme", inventario=None, semilla=42,
                      excluir_train=None, incluir_train=None, pasos_min_epoca=0):
    """Devuelve (train_loader, val_loader, test_loader).

    muestreo="ponderado" reemplaza el shuffle de train por un
    WeightedRandomSampler (ver pesos_por_estrato); val y test no cambian.
    excluir_train: ruta a la lista de teselas de TRAIN que no se cargan (franja de
    separación con val/test). Val y test nunca se recortan.
    incluir_train: ruta a la lista de las ÚNICAS teselas de train que se cargan
    (subconjunto few-shot de fewshot_subconjuntos.py).
    pasos_min_epoca: ver sampler_epoca_minima (0 = época normal).
    """
    excluir = leer_excluir(excluir_train) if excluir_train else None
    incluir = leer_excluir(incluir_train) if incluir_train else None
    ds_train = BurnedAreaDataset(data_root, "train", stats_path, augment=True,
                                 excluir=excluir, incluir=incluir)
    if excluir:
        print(f"Franja de separación: {ds_train.n_excluidas} teselas de train excluidas "
              f"({Path(excluir_train).name})")
    if incluir:
        print(f"Subconjunto de train: {len(ds_train)} teselas ({Path(incluir_train).name})")
    ds_val = BurnedAreaDataset(data_root, "val", stats_path, augment=False)
    ds_test = BurnedAreaDataset(data_root, "test", stats_path, augment=False)

    common = dict(num_workers=num_workers, pin_memory=True)
    minimo = sampler_epoca_minima(ds_train, batch_size, pasos_min_epoca)
    if muestreo == "ponderado":
        if minimo is not None:
            raise SystemExit("--muestreo ponderado y --pasos-min-epoca no se combinan")
        inv = inventario or Path(data_root) / "inventario_teselas.csv"
        sampler = _sampler_ponderado(ds_train, inv, semilla)
        train_loader = DataLoader(ds_train, batch_size=batch_size, sampler=sampler,
                                  drop_last=True, **common)
    elif minimo is not None:
        print(f"Época mínima: {pasos_min_epoca} pasos (train de {len(ds_train)} teselas "
              f"repetido sin reemplazo)")
        train_loader = DataLoader(ds_train, batch_size=batch_size, sampler=minimo,
                                  drop_last=True, **common)
    else:
        train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                                  drop_last=True, **common)
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False, **common)
    print(f"Teselas -> train={len(ds_train)}  val={len(ds_val)}  test={len(ds_test)}")
    return train_loader, val_loader, test_loader
