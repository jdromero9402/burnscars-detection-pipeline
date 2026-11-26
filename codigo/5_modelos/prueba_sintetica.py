"""
prueba_sintetica.py — Prueba de humo de las métricas AUC y del grid search.

No valida la calidad del modelo (con teselas de ruido no hay nada que aprender):
valida la MECÁNICA, que es lo que se rompe en silencio:
  0. crear_scheduler: el warmup lineal sube el LR y luego el cosine lo baja.
  1. SegMetrics: el AUC-PR/AUC-ROC por histograma coincide con sklearn
     (mismo dato, cálculo independiente).
  2. train.py entrena con los flags nuevos (--w-dice, --warmup-epochs).
  3. history.csv trae las columnas val_auc_pr / val_auc_roc.
  4. resumen.json trae auc_pr / auc_roc en test.
  5. grid_resultados.csv se genera completo y ordenado por AUC-PR de validación.
  6. la reanudación es idempotente (segunda pasada salta lo ya hecho).

Teselas de 64x64 y 2 épocas: corre en un par de minutos, incluso en CPU.

Uso (en Colab, desde la carpeta de los scripts):
    !python prueba_sintetica.py
    !python prueba_sintetica.py --model segformer   # prueba S1 + S3 (con warmup)
"""

import sys
import csv
import json
import shutil
import argparse
import subprocess
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin


N_BANDAS = 7

fallos = []


def chequeo(ok, msg):
    print(f"  [{'OK ' if ok else 'FALLA'}] {msg}")
    if not ok:
        fallos.append(msg)


# ----------------------------------------------------------------------------
# 0. Scheduler con warmup
# ----------------------------------------------------------------------------

def verificar_scheduler():
    """El warmup no se puede ver en 2 épocas de entrenamiento, así que se
    verifica el scheduler solo: se recorre el calendario de LR completo."""
    from train import crear_scheduler

    print("\n0. crear_scheduler (warmup + cosine)")
    lr0 = 6e-4

    def calendario(epochs, warmup):
        p = torch.nn.Parameter(torch.zeros(1))
        optim = torch.optim.AdamW([p], lr=lr0)
        sched = crear_scheduler(optim, epochs, warmup)
        lrs = []
        for _ in range(epochs):
            lrs.append(optim.param_groups[0]["lr"])
            sched.step()
        return lrs

    # sin warmup: idéntico al comportamiento actual (cosine puro desde lr)
    sin = calendario(10, 0)
    chequeo(abs(sin[0] - lr0) < 1e-12, f"warmup=0 arranca en lr ({sin[0]:.2e})")
    chequeo(all(sin[i] >= sin[i + 1] for i in range(len(sin) - 1)),
            "warmup=0 el LR solo baja (cosine puro)")

    # con warmup: sube 3 épocas y luego baja
    con = calendario(10, 3)
    chequeo(con[0] < lr0 / 10, f"warmup=3 arranca muy por debajo de lr ({con[0]:.2e})")
    chequeo(all(con[i] < con[i + 1] for i in range(2)),
            f"el LR sube durante el warmup ({[f'{x:.1e}' for x in con[:4]]})")
    chequeo(abs(max(con) - lr0) < 1e-9 and abs(con[3] - max(con)) < 1e-9,
            f"al terminar el warmup llega a lr ({con[3]:.2e})")
    chequeo(all(con[i] >= con[i + 1] for i in range(3, len(con) - 1)),
            "después del warmup el cosine baja monótonamente")


# ----------------------------------------------------------------------------
# 1. AUC por histograma vs sklearn
# ----------------------------------------------------------------------------

def verificar_metricas():
    """Compara SegMetrics (histograma, memoria constante) contra sklearn
    (materializa todos los píxeles). Se usa un tensor chico a propósito para
    que sklearn pueda con él; en el dataset real solo es viable el histograma."""
    from metrics import SegMetrics
    from sklearn.metrics import average_precision_score, roc_auc_score

    print("\n1. SegMetrics: AUC por histograma vs sklearn")
    torch.manual_seed(0)
    n, c, h, w = 16, 1, 64, 64          # 65.536 píxeles
    # prevalencia baja (~4%) y logits correlacionados con la etiqueta:
    # imita el desbalance y el solapamiento del problema real
    target = (torch.rand(n, c, h, w) < 0.04).float()
    logits = torch.normal(mean=torch.where(target > 0.5, 1.0, -2.0), std=1.5)

    met = SegMetrics()
    for i in range(0, n, 4):            # en varios lotes: prueba la acumulación
        met.update(logits[i:i + 4], target[i:i + 4])
    m = met.compute()

    y = target.numpy().ravel().astype(int)
    p = torch.sigmoid(logits).numpy().ravel()
    ap_sk = average_precision_score(y, p)
    roc_sk = roc_auc_score(y, p)

    chequeo(abs(m["auc_pr"] - ap_sk) < 0.01,
            f"AUC-PR hist={m['auc_pr']:.4f} vs sklearn={ap_sk:.4f}")
    chequeo(abs(m["auc_roc"] - roc_sk) < 0.005,
            f"AUC-ROC hist={m['auc_roc']:.4f} vs sklearn={roc_sk:.4f}")
    chequeo(m["auc_pr"] > y.mean(),
            f"AUC-PR ({m['auc_pr']:.4f}) por encima de la línea base "
            f"= prevalencia ({y.mean():.4f})")
    # las métricas a umbral 0.5 no se tocaron
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    iou_ref = tp / max(1, ((pred == 1) | (y == 1)).sum())
    chequeo(abs(m["iou"] - iou_ref) < 1e-6,
            f"IoU a umbral 0.5 sigue correcto ({m['iou']:.4f})")

    # caso degenerado: una sola clase -> AUC no definido, no debe reventar
    met2 = SegMetrics()
    met2.update(logits, torch.zeros_like(target))
    m2 = met2.compute()
    chequeo(np.isnan(m2["auc_pr"]) and np.isnan(m2["auc_roc"]),
            "sin píxeles positivos el AUC es nan (no 0, no excepción)")


def verificar_umbral():
    """umbral_optimo (histograma) contra un barrido de fuerza bruta sobre los
    píxeles: mismo máximo de IoU/F1 y umbral que lo reproduce."""
    from metrics import SegMetrics

    print("\n1b. Umbral óptimo por histograma vs barrido directo")
    torch.manual_seed(1)
    target = (torch.rand(8, 1, 64, 64) < 0.05).float()
    # modelo que sobre-segmenta: el óptimo debería quedar por ENCIMA de 0.5
    logits = torch.normal(mean=torch.where(target > 0.5, 2.0, -0.3), std=1.2)

    met = SegMetrics()
    met.update(logits, target)
    y = target.numpy().ravel() > 0.5
    p = torch.sigmoid(logits).numpy().ravel()

    for crit in ("iou", "f1"):
        t, v = met.umbral_optimo(crit)
        # barrido directo sobre los mismos bordes de bin
        mejor = 0.0
        for b in range(1000):
            pred = p >= b / 1000
            tp = (pred & y).sum()
            fp = (pred & ~y).sum()
            n = y.sum()
            val = tp / (n + fp) if crit == "iou" else 2 * tp / (n + tp + fp)
            mejor = max(mejor, val)
        chequeo(abs(v - mejor) < 1e-3,
                f"{crit} máximo hist={v:.4f} vs barrido={mejor:.4f} (umbral {t:.3f})")
        m_t = SegMetrics(threshold=t)
        m_t.update(logits, target)
        chequeo(abs(m_t.compute()[crit] - v) < 2e-3,
                f"SegMetrics(threshold={t:.3f}) reproduce el {crit} óptimo")
    t_iou, _ = met.umbral_optimo("iou")
    chequeo(t_iou > 0.5, f"con sobre-segmentación el umbral sube de 0.5 ({t_iou:.3f})")
    v_05 = met.compute()["iou"]
    chequeo(met.umbral_optimo("iou")[1] >= v_05 - 1e-9,
            f"el IoU calibrado nunca es menor que a 0.5 ({v_05:.4f})")


def verificar_perdidas():
    """Las tres pérdidas: finitas, con gradiente, y cerca de 0 con predicción
    perfecta. Lovász se compara además con 1 - IoU en un caso discreto."""
    from train import SegLoss, PERDIDAS, lovasz_hinge

    print("\n1c. Pérdidas (--loss / --dice-modo)")
    torch.manual_seed(2)
    target = (torch.rand(4, 1, 32, 32) < 0.1).float()
    target[3] = 0                                  # una tesela vacía
    for tipo in PERDIDAS:
        for modo in ("imagen", "lote"):
            crit = SegLoss(tipo, w_dice=0.5, dice_modo=modo)
            logits = torch.randn(4, 1, 32, 32, requires_grad=True)
            loss = crit(logits, target)
            loss.backward()
            ok = (torch.isfinite(loss).item() and logits.grad is not None
                  and torch.isfinite(logits.grad).all().item())
            perfecto = crit(torch.where(target > 0.5, 20.0, -20.0), target).item()
            chequeo(ok and perfecto < 0.05,
                    f"{tipo}/{modo}: finita con gradiente ({loss.item():.4f}), "
                    f"predicción perfecta -> {perfecto:.4f}")

    # Lovász-hinge con logits ±1 exactos: los errores son 0 (acierto) o 2
    # (fallo), y la pérdida vale 2·(1 - IoU) en una sola imagen
    t = torch.zeros(1, 1, 4, 4)
    t[0, 0, :2, :2] = 1                            # 4 px quemados
    pred = torch.zeros_like(t)
    pred[0, 0, :2, :3] = 1                         # 6 px predichos, 4 aciertos
    lg = pred * 2 - 1
    iou = 4 / 6
    lv = lovasz_hinge(lg, t).item()
    chequeo(abs(lv - 2 * (1 - iou)) < 1e-5,
            f"Lovász con logits ±1 = 2·(1-IoU): {lv:.4f} vs {2 * (1 - iou):.4f}")


def verificar_pesos_estrato():
    from dataset import pesos_por_estrato

    print("\n1d. Muestreo ponderado por estrato de hectáreas")
    ha = [0, 0, 0, 0, 0, 0, 5, 20, 30, 100, 200, 300, 400, 500]
    pesos, conteo = pesos_por_estrato(ha)
    est = np.digitize(ha, (10.0, 80.0))
    masas = [pesos[est == e].sum() for e in range(3)]
    chequeo(list(conteo) == [7, 2, 5], f"conteo por estrato {list(conteo)}")
    chequeo(np.allclose(masas, 1 / 3) and abs(pesos.sum() - 1) < 1e-12,
            f"cada estrato suma 1/3 de la probabilidad ({[round(m, 4) for m in masas]})")
    # si falta un estrato, los presentes se reparten la masa
    p2, _ = pesos_por_estrato([0, 0, 100])
    chequeo(abs(p2.sum() - 1) < 1e-12 and abs(p2[2] - 0.5) < 1e-12,
            "sin cicatrices pequeñas: 1/2 y 1/2 entre los dos estratos presentes")


# ----------------------------------------------------------------------------
# 2. Dataset sintético
# ----------------------------------------------------------------------------

def _campo_suave(rng, tam, bloque=8):
    """Campo aleatorio con estructura espacial: ruido de baja resolución
    ampliado por bloques (np.kron) + ruido fino. Evita depender de scipy."""
    bajo = rng.normal(size=(tam // bloque, tam // bloque))
    campo = np.kron(bajo, np.ones((bloque, bloque)))
    return campo + 0.3 * rng.normal(size=(tam, tam))


def crear_tesela(ruta_img, ruta_msk, rng, tam):
    """Imagen de 7 bandas + máscara binaria correlacionada con SWIR, imitando
    que el área quemada se ve en SWIR (como en el dNBR real)."""
    campo = _campo_suave(rng, tam)
    quemado = campo > np.quantile(campo, 0.80)

    # La aritmética va con la versión float: con numpy>=2 (NEP 50) un escalar
    # de Python no promueve el tipo del arreglo, así que `900 * msk` sobre un
    # uint8 desborda en vez de ampliar a int.
    señal = quemado.astype(np.float64)
    img = rng.normal(loc=1500, scale=300, size=(N_BANDAS, tam, tam))
    img[5] += 900 * señal        # swir1 sube en lo quemado
    img[6] += 1200 * señal       # swir2 sube más
    img[4] -= 600 * señal        # nir baja
    img = img.astype(np.float32)

    msk = quemado.astype(np.uint8)   # la máscara sí se guarda como uint8 0/1

    perfil = dict(driver="GTiff", height=tam, width=tam, dtype="float32",
                  crs="EPSG:32619", transform=from_origin(0, 0, 30, 30))
    with rasterio.open(ruta_img, "w", count=N_BANDAS, **perfil) as dst:
        dst.write(img)
    perfil["dtype"] = "uint8"
    with rasterio.open(ruta_msk, "w", count=1, **perfil) as dst:
        dst.write(msk[None, :, :])


def crear_dataset(root, n_por_split=(32, 16, 16), tam=64, semilla=0):
    """Estructura idéntica a la real: <root>/{train,val,test}/{images,masks} y
    stats.json con media/std por banda calculadas SOLO con train.

    n_train debe ser >= batch_size más grande del grid (16): el DataLoader de
    train usa drop_last=True, así que con menos teselas que un batch la época
    quedaría vacía.
    """
    rng = np.random.default_rng(semilla)
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)

    for split, n in zip(("train", "val", "test"), n_por_split):
        (root / split / "images").mkdir(parents=True)
        (root / split / "masks").mkdir(parents=True)
        for i in range(n):
            nombre = f"tesela_{split}_{i:03d}.tif"
            crear_tesela(root / split / "images" / nombre,
                         root / split / "masks" / nombre, rng, tam)

    # stats de train (mismo cálculo que stats.py)
    suma = np.zeros(N_BANDAS)
    suma_sq = np.zeros(N_BANDAS)
    n_px = 0
    for t in sorted((root / "train" / "images").glob("*.tif")):
        with rasterio.open(t) as src:
            arr = src.read().astype(np.float64).reshape(N_BANDAS, -1)
        suma += arr.sum(axis=1)
        suma_sq += (arr ** 2).sum(axis=1)
        n_px += arr.shape[1]
    media = suma / n_px
    std = np.sqrt(np.clip(suma_sq / n_px - media ** 2, 1e-8, None))
    with open(root / "stats.json", "w", encoding="utf-8") as f:
        json.dump({"mean": media.tolist(), "std": std.tolist(),
                   "n_bandas": N_BANDAS}, f, indent=2)

    print(f"Dataset sintético en {root}  "
          f"(train/val/test = {n_por_split}, teselas {tam}x{tam})")
    return root


# ----------------------------------------------------------------------------
# 3. Verificación de las salidas del grid
# ----------------------------------------------------------------------------

def _es_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def verificar_salidas(out_root, modelo, configs):
    import grid_search

    print("\n3. history.csv y resumen.json de cada corrida")
    for cid in configs:
        d = Path(out_root) / modelo / cid
        if not (d / "resumen.json").exists():
            chequeo(False, f"{cid}: la corrida no produjo resumen.json")
            continue

        with open(d / "history.csv", encoding="utf-8") as f:
            filas_h = list(csv.reader(f))
        cabecera = filas_h[0]
        chequeo("val_auc_pr" in cabecera and "val_auc_roc" in cabecera,
                f"{cid}/history.csv tiene val_auc_pr y val_auc_roc")
        i_pr = cabecera.index("val_auc_pr")
        chequeo(all(0.0 <= float(r[i_pr]) <= 1.0 for r in filas_h[1:]),
                f"{cid}/history.csv val_auc_pr en rango por época "
                f"({[r[i_pr] for r in filas_h[1:]]})")

        with open(d / "resumen.json", encoding="utf-8") as f:
            r = json.load(f)
        test = r["test"]
        chequeo("auc_pr" in test and "auc_roc" in test,
                f"{cid}/resumen.json test trae auc_pr y auc_roc")
        chequeo(all(_es_num(test[k]) and 0.0 <= test[k] <= 1.0
                    for k in ("auc_pr", "auc_roc")),
                f"{cid} AUC en [0,1]: AUC-PR={test['auc_pr']} "
                f"AUC-ROC={test['auc_roc']}")
        chequeo("w_dice" in r["config"] and "warmup_epochs" in r["config"],
                f"{cid}/resumen.json config registra w_dice y warmup_epochs")
        chequeo(_es_num(r.get("umbral_val")) and 0.0 <= r["umbral_val"] < 1.0
                and "iou" in r.get("val_umbral_val", {})
                and "iou" in r.get("test_umbral_val", {}),
                f"{cid}/resumen.json trae umbral_val={r.get('umbral_val')} "
                f"y métricas de val/test a ese umbral")
        vb, vt = r["val_best"].get("iou"), r["val_umbral_val"].get("iou")
        if r["config"].get("seleccion", "iou") == "iou" and _es_num(vb) and _es_num(vt):
            # mismo modelo, mismo val: calibrar nunca puede empeorar el IoU de val
            chequeo(vt >= vb - 1e-3,
                    f"{cid} IoU de val calibrado ({vt}) >= a 0.5 ({vb})")
        chequeo((d / "best.pt").exists(), f"{cid}/best.pt guardado")

    print("\n4. grid_resultados.csv")
    csv_path = Path(out_root) / "grid_resultados.csv"
    if not csv_path.exists():
        chequeo(False, "no se generó grid_resultados.csv")
        return
    with open(csv_path, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    chequeo(len(filas) == len(configs),
            f"tiene {len(configs)} filas (encontradas: {len(filas)})")
    chequeo(all(f["umbral_val"] not in ("", None) for f in filas),
            "el CSV trae umbral_val en todas las corridas")
    chequeo(list(filas[0].keys()) == grid_search.COLUMNAS,
            "columnas exactamente las esperadas (incluye val_auc_pr y test_auc_pr)")
    aucs = [float(f["val_auc_pr"]) for f in filas]
    chequeo(aucs == sorted(aucs, reverse=True),
            f"ordenado por AUC-PR de validación descendente: {aucs}")

    print("\n  Contenido de grid_resultados.csv:")
    print("   " + ",".join(grid_search.COLUMNAS))
    for f in filas:
        print("   " + ",".join(str(f[c]) for c in grid_search.COLUMNAS))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def configs_por_defecto(grupo):
    """La base + (si existe) una config con warmup, para pasar por el
    scheduler compuesto durante el entrenamiento real."""
    base = grupo[0]
    con_warmup = next((c for c in grupo[1:] if c["warmup_epochs"] > 0), None)
    return [base["config_id"], (con_warmup or grupo[1])["config_id"]]


# ----------------------------------------------------------------------------
# 6-7. Balanceo del dataset y exportación de predicciones
# ----------------------------------------------------------------------------

COLS_INV = ["split", "nombre", "evento", "yi", "xi", "px_quemados", "px_totales",
            "frac_quemado", "ha_quemadas", "es_quemada", "crs",
            "t_a", "t_b", "t_c", "t_d", "t_e", "t_f"]


def fabricar_inventario(data_root, destino, ha_train=None):
    """Inventario sintético con georreferenciación inventada pero coherente.

    Las hectáreas de train se asignan a mano (no se leen de la máscara) para
    saber de antemano qué teselas debe elegir el balanceo. Lo que se prueba aquí
    es la selección y el aumento; inventario_teselas.py tiene su propia prueba.
    """
    filas = []
    for split in ("train", "val", "test"):
        nombres = sorted(p.name for p in (Path(data_root) / split / "masks").glob("*.tif"))
        for i, nombre in enumerate(nombres):
            with rasterio.open(Path(data_root) / split / "masks" / nombre) as s:
                msk = s.read(1)
            px_q, px_t = int((msk > 0).sum()), int(msk.size)
            ha = ha_train[i] if (split == "train" and ha_train) else px_q * 0.09
            # transform distinto por tesela, para detectar si se mezclan
            res = 0.00027
            filas.append({
                "split": split, "nombre": nombre, "evento": Path(nombre).stem,
                "yi": 0, "xi": i, "px_quemados": px_q, "px_totales": px_t,
                "frac_quemado": f"{px_q / px_t:.8f}", "ha_quemadas": f"{ha:.2f}",
                "es_quemada": int(ha >= 10), "crs": "EPSG:4326",
                "t_a": f"{res:.17g}", "t_b": "0", "t_c": f"{-70.0 + i * 0.01:.17g}",
                "t_d": "0", "t_e": f"{-res:.17g}", "t_f": f"{5.0 - i * 0.01:.17g}",
            })
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS_INV)
        w.writeheader()
        w.writerows(filas)
    return filas


def _ruta_script(script):
    """En Colab todos los .py se copian juntos a /content/code; en el repo
    balancear_dataset.py vive en 4_dataset, así que se busca también ahí."""
    aqui = Path(__file__).parent / script
    if aqui.exists():
        return aqui
    hermano = Path(__file__).resolve().parents[1] / "4_dataset" / script
    return hermano if hermano.exists() else aqui


def _correr(script, argv):
    """Ejecuta un script hermano en un proceso aparte (como hace el notebook)."""
    r = subprocess.run([sys.executable, str(_ruta_script(script))] + argv,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        print(r.stdout[-2500:])
        print(r.stderr[-2500:])
    return r.returncode == 0, r.stdout


def verificar_balanceo(data_root, base):
    """balancear_dataset.py: cupos exactos, selección por área y giros válidos."""
    print("\n6. balancear_dataset.py")
    inv = base / "inventario_sintetico.csv"
    n_train = len(list((Path(data_root) / "train" / "masks").glob("*.tif")))
    # mitad con área alta (positivas) y mitad por debajo del umbral (negativas)
    mitad = n_train // 2
    ha_train = [200.0 - i for i in range(mitad)] + [i * 0.5 for i in range(n_train - mitad)]
    fabricar_inventario(data_root, inv, ha_train)

    n_pos, n_neg = mitad // 2, mitad + 4      # 4 copias giradas
    salida = base / "dataset_balanceado"
    ok, _ = _correr("balancear_dataset.py",
                    ["--data-root", str(data_root), "--inventario", str(inv),
                     "--salida", str(salida), "--n-positivas", str(n_pos),
                     "--n-negativas", str(n_neg), "--umbral-ha", "10",
                     "--semilla", "42"])
    chequeo(ok, "balancear_dataset.py termina sin error")
    if not ok:
        return None

    man = list(csv.DictReader(open(salida / "manifiesto.csv", encoding="utf-8")))
    tr = [r for r in man if r["split"] == "train"]
    cats = {}
    for r in tr:
        cats[r["categoria"]] = cats.get(r["categoria"], 0) + 1
    chequeo(cats.get("positiva") == n_pos, f"{n_pos} positivas ({cats.get('positiva')})")
    chequeo(cats.get("negativa", 0) + cats.get("negativa_aug", 0) == n_neg,
            f"{n_neg} negativas ({cats.get('negativa', 0)} reales + "
            f"{cats.get('negativa_aug', 0)} giradas)")
    chequeo(cats.get("negativa_aug", 0) == 4, f"4 copias giradas ({cats.get('negativa_aug')})")

    # las positivas elegidas son las de mayor área
    inv_ha = {r["nombre"]: float(r["ha_quemadas"])
              for r in csv.DictReader(open(inv, encoding="utf-8")) if r["split"] == "train"}
    elegidas = {r["nombre"] for r in tr if r["categoria"] == "positiva"}
    top = {n for n, _ in sorted(inv_ha.items(), key=lambda kv: -kv[1])[:n_pos]}
    chequeo(elegidas == top, "las positivas son exactamente las de mayor área quemada")

    # una copia girada: misma forma, mismo dtype, mismos píxeles quemados
    aug = [r for r in tr if r["categoria"] == "negativa_aug"]
    if aug:
        r = aug[0]
        with rasterio.open(salida / "train/masks" / r["nombre"]) as s:
            m_new, dt = s.read(), s.dtypes[0]
        with rasterio.open(Path(data_root) / "train/masks" / r["origen"]) as s:
            m_old = s.read()
        chequeo(m_new.shape == m_old.shape and dt == "uint8",
                f"la máscara girada conserva forma y dtype ({m_new.shape}, {dt})")
        chequeo(int(m_new.sum()) == int(m_old.sum()),
                "la máscara girada conserva los píxeles quemados")
        with rasterio.open(salida / "train/images" / r["nombre"]) as s:
            chequeo(s.count == N_BANDAS, f"la imagen girada conserva {s.count} bandas")

    # val y test intactos
    for sp in ("val", "test"):
        a = sorted((Path(data_root) / sp / "images").glob("*.tif"))
        b = sorted((salida / sp / "images").glob("*.tif"))
        chequeo(len(a) == len(b) and all(x.read_bytes() == y.read_bytes()
                                         for x, y in zip(a, b)),
                f"{sp}: copia byte a byte idéntica ({len(b)} teselas)")
    return inv


def verificar_predicciones(run_dir, data_root, inv, base):
    """predecir.py: 10 mejores + 10 peores como GeoTIFF georreferenciado."""
    print("\n7. predecir.py")
    from rasterio.transform import Affine

    out = base / "predicciones"
    ok, _ = _correr("predecir.py",
                    ["--run-dir", str(run_dir), "--data-root", str(data_root),
                     "--inventario", str(inv), "--split", "test", "--top", "3",
                     "--out-dir", str(out), "--batch-size", "4", "--num-workers", "0"])
    chequeo(ok, "predecir.py termina sin error")
    if not ok:
        return

    tifs = sorted(out.glob("*.tif"))
    chequeo(len(tifs) == 6, f"6 GeoTIFF (3 mejores + 3 peores) -> {len(tifs)}")
    chequeo(sum(1 for t in tifs if t.name.startswith("mejor_")) == 3, "3 marcadas como mejor_")
    chequeo(sum(1 for t in tifs if t.name.startswith("peor_")) == 3, "3 marcadas como peor_")

    geo = {r["nombre"]: r for r in csv.DictReader(open(inv, encoding="utf-8"))
           if r["split"] == "test"}
    with rasterio.open(tifs[0]) as s:
        chequeo(s.count == 4, f"4 bandas ({s.count})")
        chequeo(s.dtypes == ("float32",) * 4, f"todas float32 ({s.dtypes[0]})")
        chequeo(list(s.descriptions) == ["prob", "binaria", "verdad", "error"],
                f"bandas nombradas {list(s.descriptions)}")
        chequeo(s.crs is not None and s.transform != Affine.identity(),
                f"georreferenciado ({s.crs}, origen {s.transform.c:.5f})")
        p, b, v, e = (s.read(i) for i in (1, 2, 3, 4))

    chequeo(0.0 <= float(p.min()) and float(p.max()) <= 1.0,
            f"la probabilidad está en [0,1] ({p.min():.3f}-{p.max():.3f})")
    chequeo(set(np.unique(b)) <= {0.0, 1.0}, "la binaria solo tiene 0 y 1")
    # sin --umbral, predecir.py toma el umbral calibrado en val de resumen.json
    umbral = json.load(open(Path(run_dir) / "resumen.json", encoding="utf-8"))["umbral_val"]
    chequeo(np.array_equal(b, (p >= umbral).astype(np.float32)),
            f"la binaria corresponde a la probabilidad con el umbral de val ({umbral})")
    esperado = np.zeros_like(b)
    esperado[(b == 1) & (v == 1)] = 1
    esperado[(b == 1) & (v == 0)] = 2
    esperado[(b == 0) & (v == 1)] = 3
    chequeo(np.array_equal(e, esperado), "la banda de error concuerda con binaria y verdad")

    # el transform debe ser el que dice el inventario para ESA tesela
    nombre_tesela = None
    for n in geo:
        if Path(n).stem in tifs[0].name:
            nombre_tesela = n
            break
    if nombre_tesela:
        r = geo[nombre_tesela]
        with rasterio.open(tifs[0]) as s:
            iguales = all(abs(x - float(r[f"t_{k}"])) < 1e-12
                          for x, k in zip(list(s.transform)[:6], "abcdef"))
        chequeo(iguales, f"el transform es el del inventario para {nombre_tesela}")

    rk = out / "ranking_test.csv"
    chequeo(rk.exists(), "ranking_test.csv escrito")
    if rk.exists():
        filas = list(csv.DictReader(open(rk, encoding="utf-8")))
        n_test = len(list((Path(data_root) / "test" / "masks").glob("*.tif")))
        chequeo(len(filas) == n_test, f"el ranking cubre las {n_test} teselas ({len(filas)})")
        chequeo("soft_dice" in filas[0], "el ranking trae la columna soft_dice")
        sds = [float(f["soft_dice"]) for f in filas]
        chequeo(all(0.0 <= s <= 1.0 for s in sds),
                f"soft Dice en [0,1] ({min(sds):.4f}-{max(sds):.4f})")
        chequeo(sds == sorted(sds, reverse=True),
                "el ranking va de mayor a menor soft Dice")
    chequeo((out / "resumen_predicciones.json").exists(), "resumen_predicciones.json escrito")


def verificar_ronda2(grid_search, data_root, base, modelo, argv_grid):
    """G2-G4 (Lovász, focal + Dice por lote, muestreo ponderado) entrenan de
    punta a punta. Las configs de la ronda 2 fijan epochs=100: aquí se recortan a
    2 en memoria, sin tocar el archivo."""
    print("\n5b. Ronda 2 (--ronda 2): G2, G3, G4 a 2 épocas")
    fabricar_inventario(data_root, Path(data_root) / "inventario_teselas.csv")
    for cfg in grid_search.GRUPO_CNN_R2:
        cfg["epochs"], cfg["patience"] = 2, 2
    out_r2 = base / "runs_grid_r2"
    argv = [a if a != str(base / "runs_grid") else str(out_r2) for a in argv_grid]
    i = argv.index("--configs")
    argv[i + 1] = "G2,G3,G4"
    sys.argv = argv + ["--ronda", "2"]
    grid_search.main()

    for cid, esperado in (("G2", "Lovasz+BCE"), ("G3", "Dice+Focal"), ("G4", "Dice+BCE")):
        rj = out_r2 / modelo / cid / "resumen.json"
        if not rj.exists():
            chequeo(False, f"{cid}: no produjo resumen.json")
            continue
        r = json.load(open(rj, encoding="utf-8"))
        c = r["config"]
        chequeo(c["loss"] == esperado and c["seleccion"] == "auc_pr",
                f"{cid}: loss={c['loss']} seleccion={c['seleccion']} "
                f"dice={c['dice_modo']} muestreo={c['muestreo']}")
        chequeo(_es_num(r["test"]["auc_pr"]) and _es_num(r.get("umbral_val")),
                f"{cid}: métricas finitas (test AUC-PR={r['test']['auc_pr']}, "
                f"umbral={r.get('umbral_val')})")
    g4 = json.load(open(out_r2 / modelo / "G4" / "resumen.json", encoding="utf-8"))
    chequeo(g4["config"]["muestreo"] == "ponderado", "G4 usó el muestreo ponderado")


def verificar_franja(grid_search, data_root, base, modelo, argv_grid):
    """--excluir-train: quita de train exactamente las teselas de la lista, no toca
    val/test, falla con nombres ajenos y queda registrado en resumen.json."""
    from dataset import BurnedAreaDataset, crear_dataloaders

    print("\n5f. Franja de separación (--excluir-train)")
    train = sorted(p.name for p in (Path(data_root) / "train" / "masks").glob("*.tif"))
    lista = base / "excluir_sintetica.csv"
    quitar = train[:5]
    with open(lista, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["nombre", "evento", "px_quemados", "n_eval_cerca", "eventos_eval_cerca"])
        for n in quitar:
            w.writerow([n, "x", 0, 1, "y"])

    tr, va, te = crear_dataloaders(data_root, 4, 0, excluir_train=lista)
    chequeo(len(tr.dataset) == len(train) - 5 and not set(quitar) & set(tr.dataset.nombres),
            f"train pierde exactamente las 5 teselas de la lista ({len(train)} -> {len(tr.dataset)})")
    n_val = len(list((Path(data_root) / "val" / "masks").glob("*.tif")))
    n_test = len(list((Path(data_root) / "test" / "masks").glob("*.tif")))
    chequeo(len(va.dataset) == n_val and len(te.dataset) == n_test,
            f"val y test sin cambios ({len(va.dataset)} / {len(te.dataset)})")
    try:
        BurnedAreaDataset(data_root, "train", excluir={"no_existe.tif"})
        chequeo(False, "una lista con teselas ajenas debió fallar")
    except SystemExit:
        chequeo(True, "una lista con teselas que no están en train falla con un mensaje")

    out_f = base / "runs_franja"
    argv = [a if a != str(base / "runs_grid") else str(out_f) for a in argv_grid]
    argv[argv.index("--configs") + 1] = "G3"
    sys.argv = argv + ["--ronda", "2", "--excluir-train", str(lista)]
    grid_search.main()
    rj = out_f / modelo / "G3" / "resumen.json"
    if not rj.exists():
        chequeo(False, "la corrida con franja no produjo resumen.json")
        return
    c = json.load(open(rj, encoding="utf-8"))["config"]
    chequeo(c.get("n_train") == len(train) - 5 and c.get("n_train_excluidas") == 5
            and c.get("excluir_train") == lista.name,
            f"resumen.json registra la franja (n_train={c.get('n_train')}, "
            f"excluidas={c.get('n_train_excluidas')}, lista={c.get('excluir_train')})")
    filas = list(csv.DictReader(open(out_f / "grid_resultados.csv", encoding="utf-8")))
    chequeo(filas and filas[0]["n_train"] == str(len(train) - 5),
            f"grid_resultados.csv trae n_train ({filas[0]['n_train'] if filas else '-'})")

    # tabla final y curvas sobre la corrida con franja (secciones 15.5 y 15.6)
    import matplotlib
    matplotlib.use("Agg")
    from tabla_final import tabla_final
    from curvas import graficar_curvas
    res = tabla_final([out_f], salida_dir=base / "res_franja", sufijo="_limpio",
                      modelos=[modelo], finales=["G3"])
    chequeo(res["modelo_final"] == modelo and Path(res["run_final"]) == out_f / modelo / "G3"
            and (base / "res_franja" / "tabla_final_limpio.csv").exists(),
            "tabla_final.py elige modelo/corrida por val y guarda tabla_final_limpio.csv")
    tabla = graficar_curvas({modelo: [(42, out_f / modelo / "G3")]},
                            salida_dir=base / "res_franja" / "curvas", mostrar=False)
    pngs = [base / "res_franja" / "curvas" / p for p in ("curvas_auc_pr.png", "curvas_perdida.png")]
    chequeo(all(p.exists() and p.stat().st_size > 1000 for p in pngs) and len(tabla) == 1,
            "curvas.py dibuja AUC-PR y pérdida (2 PNG + tabla de valores)")


def verificar_semillas(grid_search):
    """G3_s7 y G3_s123 deben ser G3 con otra semilla y nada más: si difirieran
    en cualquier otro flag, la dispersión entre semillas mezclaría efectos."""
    from types import SimpleNamespace

    print("\n5d. Corridas finales: G3 con semillas 42 / 7 / 123")
    base = SimpleNamespace(data_root="d", out_root="o", epochs=50, patience=8,
                           semilla=42, num_workers=0, inventario=None, amp=False)
    grupo = {c["config_id"]: c for c in grid_search.GRUPOS_POR_RONDA[2]["unet"]}
    args = {cid: vars(grid_search.construir_args("unet", grupo[cid], base))
            for cid in grid_search.FINALES}
    semillas = {cid: a["semilla"] for cid, a in args.items()}
    chequeo(semillas == {"G3": 42, "G3_s7": 7, "G3_s123": 123},
            f"semillas por config {semillas}")
    ignorar = {"semilla", "out_dir", "config_id"}
    ref = {k: v for k, v in args["G3"].items() if k not in ignorar}
    for cid in ("G3_s7", "G3_s123"):
        otro = {k: v for k, v in args[cid].items() if k not in ignorar}
        difs = {k for k in ref if ref[k] != otro.get(k)}
        chequeo(not difs, f"{cid} es G3 salvo la semilla (difiere en: {difs or 'nada'})")
    modelos = set(grid_search.GRUPOS_POR_RONDA[2])
    chequeo(modelos == {"unet", "deeplab", "segformer"},
            f"la ronda 2 está definida para los tres modelos ({sorted(modelos)})")
    mismas = all(grid_search.GRUPOS_POR_RONDA[2][m] is grid_search.GRUPOS_POR_RONDA[2]["unet"]
                 for m in modelos)
    chequeo(mismas, "los tres modelos usan exactamente las mismas configs (equidad)")


def verificar_por_grupo(out_root, modelo, cid, data_root, base):
    """evaluar_por_grupo.py: el grupo completo reproduce el test del resumen.json
    y limpia + contaminada suman lo mismo que completo en cada definición."""
    print("\n5e. evaluar_por_grupo.py (test limpio / contaminado)")
    rng = np.random.default_rng(3)
    nombres = sorted(p.name for p in (Path(data_root) / "test" / "masks").glob("*.tif"))
    fuga = base / "fuga_sintetica.csv"
    with open(fuga, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "nombre", "contaminada_cicatriz",
                    "contaminada_principal", "contaminada_territorio"])
        for n in nombres:
            terr = rng.random() < 0.6                 # anidadas, como las reales
            prin = terr and rng.random() < 0.5
            cic = prin and rng.random() < 0.5
            w.writerow(["test", n, int(cic), int(prin), int(terr)])
    salida = base / "fuga_por_grupo.csv"
    run_dir = Path(out_root) / modelo / cid
    ok, _ = _correr("evaluar_por_grupo.py",
                    ["--runs", str(run_dir), "--data-root", str(data_root),
                     "--grupos", str(fuga), "--salida", str(salida),
                     "--batch-size", "4", "--num-workers", "0"])
    chequeo(ok, "evaluar_por_grupo.py termina sin error")
    if not ok:
        return
    df = list(csv.DictReader(open(salida, encoding="utf-8")))
    r = json.load(open(run_dir / "resumen.json", encoding="utf-8"))
    comp = next(f for f in df if f["grupo"] == "completo")
    chequeo(abs(float(comp["auc_pr"]) - r["test"]["auc_pr"]) < 2e-3
            and abs(float(comp["iou_05"]) - r["test"]["iou"]) < 2e-3,
            f"completo reproduce el test del resumen.json (AUC-PR {float(comp['auc_pr']):.4f} "
            f"vs {r['test']['auc_pr']}, IoU {float(comp['iou_05']):.4f} vs {r['test']['iou']})")
    for d in ("cicatriz", "principal", "territorio"):
        lim = next(f for f in df if f["definicion"] == d and f["grupo"] == "limpia")
        con = next(f for f in df if f["definicion"] == d and f["grupo"] == "contaminada")
        chequeo(int(lim["n_teselas"]) + int(con["n_teselas"]) == int(comp["n_teselas"])
                and int(lim["px_quemados"]) + int(con["px_quemados"]) == int(comp["px_quemados"]),
                f"{d}: limpia + contaminada = completo "
                f"({lim['n_teselas']} + {con['n_teselas']} teselas)")


def verificar_calibrar(out_root, modelo, cid, data_root):
    """calibrar_umbral.py sobre una corrida ya hecha: se borra su umbral (como
    una corrida de la ronda 1) y el script debe reponer el mismo valor."""
    print("\n5c. calibrar_umbral.py sobre una corrida existente")
    rj = Path(out_root) / modelo / cid / "resumen.json"
    r = json.load(open(rj, encoding="utf-8"))
    umbral_train = r.pop("umbral_val")
    for k in ("criterio_umbral", "val_umbral_val", "test_umbral_val"):
        r.pop(k, None)
    json.dump(r, open(rj, "w", encoding="utf-8"), indent=2)

    ok, _ = _correr("calibrar_umbral.py",
                    ["--grid-root", str(out_root), "--data-root", str(data_root),
                     "--num-workers", "0", "--batch-size", "4"])
    chequeo(ok, "calibrar_umbral.py termina sin error")
    r2 = json.load(open(rj, encoding="utf-8"))
    chequeo(r2.get("umbral_val") == umbral_train,
            f"repone el mismo umbral que train.py ({r2.get('umbral_val')} vs {umbral_train})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unet",
                    choices=["unet", "deeplab", "segformer"])
    ap.add_argument("--configs", default=None,
                    help="config_ids a probar (def: base + una con warmup)")
    ap.add_argument("--tmp", default="_prueba_sintetica",
                    help="carpeta de trabajo (se borra al empezar)")
    ap.add_argument("--conservar", action="store_true",
                    help="no borrar la carpeta de trabajo al terminar")
    args = ap.parse_args()

    import grid_search

    base = Path(args.tmp)
    data_root = base / "dataset"
    out_root = base / "runs_grid"

    grupo = grid_search.GRUPOS_POR_MODELO[args.model]
    configs = ([c.strip().upper() for c in args.configs.split(",")]
               if args.configs else configs_por_defecto(grupo))

    verificar_scheduler()
    verificar_metricas()
    verificar_umbral()
    verificar_perdidas()
    verificar_pesos_estrato()

    print("\n2. Entrenamiento real sobre datos sintéticos")
    crear_dataset(data_root)

    argv_grid = [
        "grid_search.py",
        "--data-root", str(data_root),
        "--out-root", str(out_root),
        "--only", args.model,
        "--configs", ",".join(configs),
        "--epochs", "2",
        "--patience", "2",
        "--num-workers", "0",   # sin workers: evita el spawn en CPU/Windows
    ]
    if not torch.cuda.is_available():
        argv_grid.append("--no-amp")   # AMP solo aplica en CUDA

    print(f"   corriendo {args.model} con {configs} (2 épocas)\n")
    sys.argv = list(argv_grid)
    grid_search.main()

    verificar_salidas(out_root, args.model, configs)

    print(f"\n5. Idempotencia (debe saltar las {len(configs)} corridas)")
    sys.argv = list(argv_grid) + ["--dry-run"]
    grid_search.main()
    hechas = all((out_root / args.model / c / "resumen.json").exists()
                 for c in configs)
    chequeo(hechas, "las corridas quedan marcadas como HECHAS al reanudar")

    if args.model in grid_search.GRUPOS_POR_RONDA[2]:
        verificar_ronda2(grid_search, data_root, base, args.model, argv_grid)
        verificar_franja(grid_search, data_root, base, args.model, argv_grid)
    verificar_semillas(grid_search)
    verificar_calibrar(out_root, args.model, configs[0], data_root)
    verificar_por_grupo(out_root, args.model, configs[0], data_root, base)

    inv = verificar_balanceo(data_root, base)
    if inv is not None:
        # best.pt de la primera corrida del grid: sirve para probar la exportación
        verificar_predicciones(out_root / args.model / configs[0], data_root, inv, base)

    if not args.conservar:
        shutil.rmtree(base, ignore_errors=True)
        print(f"\n(carpeta {base} borrada; usa --conservar para dejarla)")

    print("\n" + "=" * 68)
    if fallos:
        print(f"PRUEBA FALLIDA ({len(fallos)} problemas):")
        for f in fallos:
            print(f"  - {f}")
        raise SystemExit(1)
    print("PRUEBA SINTÉTICA OK: AUC-PR/AUC-ROC integrados en val y test, "
          "flags nuevos operativos,")
    print("grid_resultados.csv generado con las columnas de AUC y ordenado "
          "por AUC-PR de validación.")
    print("=" * 68)


if __name__ == "__main__":
    main()
