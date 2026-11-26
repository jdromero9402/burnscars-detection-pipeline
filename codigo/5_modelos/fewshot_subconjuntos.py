"""
fewshot_subconjuntos.py — Subconjuntos de train por EVENTO para el análisis few-shot.

Para cada semilla y cada k (número de eventos de train) escribe la lista de teselas
que fewshot.py pasa como --incluir-train. Diseño:

- Por EVENTO, no por tesela: un evento entra con todas sus teselas. Teselas vecinas
  de un mismo incendio son casi la misma imagen; contarlas por separado inflaría
  la cantidad real de información.
- Sobre el train CON FRANJA: las teselas de excluir_train_franja.csv nunca entran,
  igual que en las corridas completas (runs_limpio, runs_gfm).
- Solo eventos con área quemada > 0 en sus teselas.
- Estratificado por tamaño: los eventos se barajan dentro de cada cuartil de área
  quemada (ha del evento en el train) y se intercalan entre cuartiles, en orden
  aleatorio en cada ronda. Así hasta k=10 mezcla incendios chicos y grandes como
  el train completo.
- Anidado: k=10 ⊂ k=25 ⊂ ... (prefijos de la misma lista ordenada). Las curvas
  salen menos ruidosas, porque cada k agrega eventos en vez de cambiarlos todos.
- Una lista por semilla (42, 7, 123): la misma semilla se usa para el subconjunto
  y para entrenar, y los tres modelos ven exactamente los mismos subconjuntos
  (comparación pareada).

Salidas en --salida:
    incluir_k{k}_s{semilla}.csv   columnas nombre, evento (formato de leer_excluir)
    subconjuntos.csv              k, semilla, eventos, teselas, ha, prevalencia

Uso:
    python fewshot_subconjuntos.py --inventario <data>/inventario_teselas.csv \\
        --excluir <data>/excluir_train_franja.csv --salida <data>/fewshot
"""

import random
import argparse
from pathlib import Path

import pandas as pd

from dataset import leer_excluir

KS = [10, 25, 50, 100, 250]
SEMILLAS = [42, 7, 123]


def eventos_de_train(inventario, excluir):
    """(teselas de train sin la franja, DataFrame por evento con ha y cuartil)."""
    inv = pd.read_csv(inventario)
    tr = inv[inv["split"] == "train"].copy()
    fuera = leer_excluir(excluir) if excluir else set()
    ajenas = fuera - set(tr["nombre"])
    if ajenas:
        raise SystemExit(f"{len(ajenas)} teselas de la franja no están en el train del "
                         f"inventario (ej. {sorted(ajenas)[0]}): ¿otro dataset?")
    tr = tr[~tr["nombre"].isin(fuera)]
    ev = tr.groupby("evento").agg(ha=("ha_quemadas", "sum"), teselas=("nombre", "size"))
    sin_quemado = int((ev["ha"] <= 0).sum())
    ev = ev[ev["ha"] > 0].copy()
    ev["cuartil"] = pd.qcut(ev["ha"].rank(method="first"), 4, labels=False)
    print(f"Train con franja: {len(tr)} teselas, {len(ev)} eventos con quemado "
          f"({sin_quemado} eventos sin quemado, fuera del muestreo)")
    return tr, ev


def orden_estratificado(ev, semilla):
    """Lista de eventos: barajados dentro de cada cuartil e intercalados por rondas."""
    rng = random.Random(semilla)
    grupos = []
    for q in sorted(ev["cuartil"].unique()):
        g = sorted(ev.index[ev["cuartil"] == q])
        rng.shuffle(g)
        grupos.append(g)
    orden = []
    while any(grupos):
        ronda = [g for g in grupos if g]
        rng.shuffle(ronda)                     # qué cuartil va primero en esta ronda
        for g in ronda:
            orden.append(g.pop(0))
    return orden


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventario", required=True)
    ap.add_argument("--excluir", default=None, help="excluir_train_franja.csv")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--ks", default=",".join(map(str, KS)))
    ap.add_argument("--semillas", default=",".join(map(str, SEMILLAS)))
    args = ap.parse_args()
    ks = sorted(int(k) for k in args.ks.split(","))
    semillas = [int(s) for s in args.semillas.split(",")]
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    tr, ev = eventos_de_train(args.inventario, args.excluir)
    if ks[-1] > len(ev):
        raise SystemExit(f"k={ks[-1]} supera los {len(ev)} eventos disponibles")
    fuera = leer_excluir(args.excluir) if args.excluir else set()

    filas = []
    for s in semillas:
        orden = orden_estratificado(ev, s)
        previo = set()
        for k in ks:
            eventos = set(orden[:k])
            assert previo <= eventos, "los subconjuntos deben ser anidados"
            previo = eventos
            sub = tr[tr["evento"].isin(eventos)]
            assert not (set(sub["nombre"]) & fuera), "una tesela de la franja se coló"
            sub[["nombre", "evento"]].to_csv(salida / f"incluir_k{k}_s{s}.csv", index=False)
            filas.append({
                "k": k, "semilla": s, "eventos": len(eventos), "teselas": len(sub),
                "ha_quemadas": round(sub["ha_quemadas"].sum(), 1),
                "prevalencia": round(sub["px_quemados"].sum() / sub["px_totales"].sum(), 5),
                "eventos_por_cuartil": "/".join(
                    str(int((ev.loc[list(eventos), "cuartil"] == q).sum())) for q in range(4)),
            })
    resumen = pd.DataFrame(filas)
    total = {"k": "todos", "semilla": "-", "eventos": len(ev), "teselas": len(tr),
             "ha_quemadas": round(tr["ha_quemadas"].sum(), 1),
             "prevalencia": round(tr["px_quemados"].sum() / tr["px_totales"].sum(), 5),
             "eventos_por_cuartil": "/".join(str(int((ev["cuartil"] == q).sum())) for q in range(4))}
    resumen = pd.concat([resumen, pd.DataFrame([total])], ignore_index=True)
    resumen.to_csv(salida / "subconjuntos.csv", index=False)
    print(resumen.to_string(index=False))
    print(f"\n{len(filas)} listas en {salida}")


if __name__ == "__main__":
    main()
