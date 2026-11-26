"""
metrics.py — Métricas de segmentación binaria para área quemada.

Todas se calculan sobre la CLASE POSITIVA (quemado). Nunca se reporta accuracy:
con desbalance fuerte la accuracy es engañosa (predecir "nada quemado" da >90%).

Se acumulan por lotes con un contador de TP/FP/FN a nivel de píxel sobre todo el
conjunto (dataset-level), que es la forma estándar y estable de reportar IoU/F1
en segmentación. El umbral de binarización de la predicción es 0.5 sobre la
probabilidad (sigmoid del logit).

Además de las métricas a umbral fijo, se calculan métricas de ÁREA BAJO LA CURVA
sobre las probabilidades (independientes del umbral):
- AUC-PR  (precision-recall): MÉTRICA PRINCIPAL. Con desbalance fuerte es la
  referencia correcta, porque su línea base es la prevalencia de la clase
  positiva y no se infla con los verdaderos negativos.
- AUC-ROC: secundaria. Optimista bajo desbalance (los TN dominan el FPR), se
  reporta solo para comparar con literatura.

Cómo se calculan sin quedarse sin memoria: guardar la probabilidad de cada píxel
del conjunto de evaluación son decenas de millones de floats. En vez de eso se
acumula un HISTOGRAMA de probabilidades por clase (conteo de píxeles positivos y
negativos que caen en cada bin de [0,1]). Barrer los bins de mayor a menor
probabilidad equivale a barrer umbrales, y de los acumulados salen TP/FP para
cada umbral, y de ahí las curvas PR y ROC. El costo de memoria es constante
(dos vectores de `bins` enteros) en lugar de O(n_píxeles).
"""

import numpy as np
import torch

# Resolución del histograma. El costo de memoria es despreciable (dos vectores
# de 1000 enteros), así que se usa resolución alta a propósito: las
# probabilidades de un modelo de segmentación entrenado se apelotonan en los
# extremos (cerca de 0 y de 1), y ahí es donde se define la parte relevante de
# la curva PR. Con 100-200 bins el AUC-PR queda visiblemente cuantizado.
BINS_DEFECTO = 1000

# np.trapezoid es el nombre nuevo (numpy>=2); np.trapz el de siempre. Colab
# puede traer cualquiera de los dos.
_trapecio = getattr(np, "trapezoid", None) or np.trapz


def auc_desde_histograma(hist_pos, hist_neg):
    """Deriva AUC-PR y AUC-ROC de los histogramas de probabilidad por clase.

    hist_pos[b] = nº de píxeles con etiqueta 1 cuya probabilidad cayó en el bin b
    hist_neg[b] = idem con etiqueta 0
    Los bins van de menor a mayor probabilidad: el bin b cubre
    [b/bins, (b+1)/bins).

    Devuelve (auc_pr, auc_roc, curvas) donde curvas trae recall/precision/fpr
    por si se quieren graficar. Si falta una de las dos clases el AUC no está
    definido y se devuelve nan.
    """
    hp = np.asarray(hist_pos, dtype=np.float64)
    hn = np.asarray(hist_neg, dtype=np.float64)
    n_pos = hp.sum()
    n_neg = hn.sum()

    if n_pos == 0 or n_neg == 0:
        vacio = {"recall": np.array([]), "precision": np.array([]),
                 "fpr": np.array([]), "tpr": np.array([])}
        return float("nan"), float("nan"), vacio

    # Barrido de umbrales de alto a bajo: acumular desde el último bin hacia
    # atrás. El primer punto (todo predicho negativo) se añade explícitamente
    # como TP=FP=0 para anclar las curvas en recall=0 / fpr=0.
    tp = np.concatenate(([0.0], np.cumsum(hp[::-1])))
    fp = np.concatenate(([0.0], np.cumsum(hn[::-1])))

    tpr = tp / n_pos            # = recall
    fpr = fp / n_neg
    auc_roc = float(_trapecio(tpr, fpr))

    predichos = tp + fp
    precision = np.divide(tp, predichos, out=np.ones_like(tp),
                          where=predichos > 0)
    # En el primer punto no hay predicciones positivas y la precision no existe:
    # se replica la del punto siguiente (misma convención que la curva PR de
    # sklearn, que ancla el extremo de recall=0 en la precision más alta).
    if precision.size > 1:
        precision[0] = precision[1]

    # Regla del trapecio sobre la curva PR ya discretizada por los bins. Con
    # resolución alta coincide con la average precision hasta el 3er-4to decimal.
    auc_pr = float(_trapecio(precision, tpr))

    curvas = {"recall": tpr, "precision": precision, "fpr": fpr, "tpr": tpr}
    return auc_pr, auc_roc, curvas


def umbral_optimo(hist_pos, hist_neg, criterio="iou"):
    """Umbral de probabilidad que maximiza IoU o F1, a partir del histograma.

    Usa el mismo barrido que auc_desde_histograma: al bajar el umbral hasta el
    borde inferior del bin b, se predicen positivos todos los píxeles de los
    bins >= b. Con esos acumulados:
        IoU(t) = TP / (n_pos + FP)        F1(t) = 2TP / (n_pos + TP + FP)
    (n_pos = TP + FN es constante).

    Pensado para calibrar el umbral en VALIDACIÓN y aplicarlo después a test;
    elegirlo en test sesgaría las métricas reportadas.

    Devuelve (umbral, valor_del_criterio). El umbral es el borde inferior del
    bin, así que `prob >= umbral` reproduce exactamente los TP/FP del barrido.
    Si falta la clase positiva devuelve (0.5, nan): no hay nada que optimizar.
    """
    if criterio not in ("iou", "f1"):
        raise ValueError(f"criterio debe ser 'iou' o 'f1', no '{criterio}'")
    hp = np.asarray(hist_pos, dtype=np.float64)
    hn = np.asarray(hist_neg, dtype=np.float64)
    bins = hp.size
    n_pos = hp.sum()
    if n_pos == 0:
        return 0.5, float("nan")

    # acumulado desde el bin más alto: posición k <-> umbral (bins-1-k)/bins
    tp = np.cumsum(hp[::-1])
    fp = np.cumsum(hn[::-1])
    if criterio == "iou":
        valor = tp / (n_pos + fp)
    else:
        valor = 2 * tp / (n_pos + tp + fp)
    k = int(np.argmax(valor))
    return (bins - 1 - k) / bins, float(valor[k])


class SegMetrics:
    """Acumula TP/FP/FN/TN y el histograma de probabilidades por clase.

    Calcula IoU, F1, precision y recall (a umbral `threshold`) más AUC-PR y
    AUC-ROC (sobre las probabilidades, sin umbral).
    """

    def __init__(self, threshold=0.5, bins=BINS_DEFECTO):
        self.threshold = threshold
        self.bins = bins
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        # Se crean en el device del primer lote (GPU) para no traer datos a CPU
        # en cada batch; solo se bajan al final, en compute().
        self.hist_pos = None
        self.hist_neg = None

    @torch.no_grad()
    def update(self, logits, target):
        """logits: (N,1,H,W) sin activar. target: (N,1,H,W) en {0,1}."""
        prob = torch.sigmoid(logits)
        pred = (prob >= self.threshold).float()
        t = (target >= 0.5).float()

        self.tp += torch.sum((pred == 1) & (t == 1)).item()
        self.fp += torch.sum((pred == 1) & (t == 0)).item()
        self.fn += torch.sum((pred == 0) & (t == 1)).item()
        self.tn += torch.sum((pred == 0) & (t == 0)).item()

        # --- histograma de probabilidades por clase ---
        if self.hist_pos is None:
            self.hist_pos = torch.zeros(self.bins, dtype=torch.int64,
                                        device=prob.device)
            self.hist_neg = torch.zeros(self.bins, dtype=torch.int64,
                                        device=prob.device)
        # prob=1.0 exacto caería en el bin `bins`; el clamp lo manda al último.
        idx = torch.clamp((prob.detach().float() * self.bins).long(),
                          0, self.bins - 1)
        es_pos = t > 0.5
        self.hist_pos += torch.bincount(idx[es_pos], minlength=self.bins)
        self.hist_neg += torch.bincount(idx[~es_pos], minlength=self.bins)

    def compute(self):
        eps = 1e-8
        tp, fp, fn = self.tp, self.fp, self.fn
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)  # = Dice

        if self.hist_pos is None:
            auc_pr = auc_roc = float("nan")
        else:
            auc_pr, auc_roc, _ = auc_desde_histograma(
                self.hist_pos.cpu().numpy(), self.hist_neg.cpu().numpy())

        return {
            "iou": iou,
            "f1": f1,           # equivalente a Dice para clase binaria
            "precision": precision,
            "recall": recall,
            "auc_pr": auc_pr,   # principal (robusta al desbalance)
            "auc_roc": auc_roc,  # secundaria
        }

    def umbral_optimo(self, criterio="iou"):
        """(umbral, valor) que maximiza IoU/F1 sobre lo acumulado. Ver la
        función umbral_optimo()."""
        if self.hist_pos is None:
            return 0.5, float("nan")
        return umbral_optimo(self.hist_pos.cpu().numpy(),
                             self.hist_neg.cpu().numpy(), criterio)

    def curvas(self):
        """Curvas PR y ROC discretizadas, para graficar en el notebook."""
        if self.hist_pos is None:
            return {}
        _, _, curvas = auc_desde_histograma(
            self.hist_pos.cpu().numpy(), self.hist_neg.cpu().numpy())
        return curvas


def formatear(metricas):
    return (f"IoU={metricas['iou']:.4f}  F1={metricas['f1']:.4f}  "
            f"P={metricas['precision']:.4f}  R={metricas['recall']:.4f}  "
            f"AUC-PR={metricas['auc_pr']:.4f}  AUC-ROC={metricas['auc_roc']:.4f}")
