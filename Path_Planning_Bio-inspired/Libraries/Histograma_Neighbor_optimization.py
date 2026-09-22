"""
Histogram_Neighbor_optimized.py

Refactor y optimización del post-procesamiento de caminos
obtenidos por algoritmos bioinspirados (PSO/MFO/CPO/MESSI).

Conserva la API pública original:
- class Histograma_Neighbor
  - best_value_bioinspired_histograma(x_position, y_position)
  - best_neighbor(x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y,
                  flag, AU, xMax_leader, xMin_leader, select_function, select_scene)

Mejoras:
- Histograma robusto con NumPy (sin suponer orden de puntos).
- Búsqueda de vecino con manejo de índices (sin .index sobre float).
- Ventana ("janela") adaptativa con límites seguros.
- Umbral de densidad normalizado por longitud del camino.
- Parámetros expuestos vía dataclass.
- Logging en vez de prints; docstrings y type hints.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# Importa los algoritmos bioinspirados tal como los usa tu proyecto
# (ajusta el import si tu estructura cambia)
from Libraries.Bioinspired_Algorithm import PSO, MFO, CPO, MESSI

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")


# ----------------------------
# Configuración del refinador
# ----------------------------
@dataclass
class NeighborRefineConfig:
    # tamaño de bin para histograma (unidades del mapa)
    delta: float = 1.0

    # ventana inicial/máxima/mínima para saltar hacia atrás
    janela_init: int = 3
    janela_max: int = 6
    janela_min: int = 2

    # máximo de rondas de refinamiento adaptativo
    max_refinements: int = 5

    # umbral de densidad normalizada: max(count_x, count_y) / len(path)
    # si supera este valor, se aumenta la ventana y se vuelve a refinar
    density_threshold: float = 0.6

    # protección numérica
    eps: float = 1e-12


class Histograma_Neighbor:
    """
    Clase que toma un camino base (de PSO/MFO/CPO/MESSI) y lo refina
    usando una ventana de vecindad hacia atrás y un criterio de densidad
    (histograma) para reducir zig-zags o puntos redundantes.
    """

    def __init__(self, cfg: NeighborRefineConfig | None = None):
        self.cfg = cfg or NeighborRefineConfig()

    # -------------------------------
    # Histograma robusto con NumPy
    # -------------------------------
    def best_value_bioinspired_histograma(
        self, x_position: List[float], y_position: List[float]
    ) -> Tuple[int, int]:
        """
        Calcula el máximo conteo por bin (delta) en X e Y.
        No asume orden; usa numpy.histogram.

        Returns:
            (max_count_x, max_count_y)
        """
        if len(x_position) == 0:
            return 0, 0

        delta = max(self.cfg.delta, self.cfg.eps)

        # Rango seguro de bins
        x_arr = np.asarray(x_position, dtype=float)
        y_arr = np.asarray(y_position, dtype=float)

        x_min, x_max = np.min(x_arr), np.max(x_arr)
        y_min, y_max = np.min(y_arr), np.max(y_arr)

        # Asegurar al menos 1 bin
        x_bins = np.arange(x_min, x_max + delta + self.cfg.eps, delta)
        y_bins = np.arange(y_min, y_max + delta + self.cfg.eps, delta)

        hist_x, _ = np.histogram(x_arr, bins=x_bins)
        hist_y, _ = np.histogram(y_arr, bins=y_bins)

        return int(hist_x.max(initial=0)), int(hist_y.max(initial=0))

    # -----------------------------------------------
    # Búsqueda del mejor vecino y refinamiento
    # -----------------------------------------------
    def best_neighbor(
        self,
        x_init_aux: List[float],
        y_init_aux: List[float],
        x_end: float,
        y_end: float,
        square_value_x,  # para PP: lista de intervalos x de obstáculos; para COMPARE: polígonos (x)
        square_value_y,  # para PP: lista de intervalos y de obstáculos; para COMPARE: no usado
        _flag: int,
        AU: str,                 # 'PSO' | 'MFO' | 'CPO' | 'MESSI'
        xMax_leader: float,
        xMin_leader: float,
        select_function: str,    # 'PP' | 'COMPARE'
        select_scene: str,       # no se usa aquí, se mantiene por compatibilidad
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        """
        Ejecuta el algoritmo bioinspirado para obtener un camino base y lo refina.

        Returns:
            x_best_neighbor, y_best_neighbor, x_bio, y_bio
            - (x_best_neighbor, y_best_neighbor): camino refinado (adelgazado)
            - (x_bio, y_bio): camino crudo del optimizador (sin refinar)
        """

        # -------------------------
        # 1) Ejecutar optimizador
        # -------------------------
        x0 = float(x_init_aux[-1])
        y0 = float(y_init_aux[-1])

        if AU.upper() == "PSO":
            alg = PSO()
            x_bio, y_bio = alg.PSO_PP(
                x0, y0, x_end, y_end,
                square_value_x, square_value_y,
                xMax_leader, xMin_leader,
                select_function,
            )
        elif AU.upper() == "MFO":
            alg = MFO()
            # En MFO, la firma usa ub/lb (upper/lower bounds)
            x_bio, y_bio = alg.MFO_PP(
                x0, y0, x_end, y_end,
                square_value_x, square_value_y,
                xMax_leader, xMin_leader,
                select_function,
            )
        elif AU.upper() == "CPO":
            alg = CPO()
            x_bio, y_bio = alg.CPO_PP(
                x0, y0, x_end, y_end,
                square_value_x, square_value_y,
                xMax_leader, xMin_leader,
                select_function,
            )
        elif AU.upper() == "MESSI":
            alg = MESSI()
            x_bio, y_bio = alg.GOAT_PP(
                x0, y0, x_end, y_end,
                square_value_x, square_value_y,
                xMax_leader, xMin_leader,
                select_function,
            )
        else:
            raise ValueError(f"Algoritmo desconocido: {AU!r}")

        # Convertir a arrays para trabajar con índices
        x_bio_arr = np.asarray(x_bio, dtype=float)
        y_bio_arr = np.asarray(y_bio, dtype=float)

        if len(x_bio_arr) != len(y_bio_arr) or len(x_bio_arr) < 2:
            # Camino trivial o inválido: devolvemos tal cual
            logger.warning("Camino bioinspirado con longitud insuficiente; se devuelve sin refinar.")
            return x_bio, y_bio, x_bio, y_bio

        # -----------------------------------------------
        # 2) Refinamiento por ventana y vecino más cercano
        # -----------------------------------------------
        cfg = self.cfg

        def refine_once(janela: int) -> Tuple[np.ndarray, np.ndarray]:
            """
            Toma el camino base y lo “adelgaza” recorriendo desde el final
            hacia el principio usando la ventana 'janela' y escogiendo el
            vecino (índice) que minimiza la distancia al punto actual.
            """
            n = len(x_bio_arr)
            # seguridad de ventana
            janela_eff = max(cfg.janela_min, min(janela, cfg.janela_max))

            indices_ref = [n - 1]  # comenzamos en el último punto (meta)
            cur_idx = n - 1

            while cur_idx > 0:
                # candidatos: [cur_idx - janela_eff, cur_idx - 1]
                lo = max(0, cur_idx - janela_eff)
                hi = cur_idx - 1
                if lo > hi:
                    # No hay candidatos; retrocede 1 por seguridad
                    next_idx = cur_idx - 1
                else:
                    # elige el índice con menor distancia euclidiana al punto actual
                    dx = x_bio_arr[lo:cur_idx] - x_bio_arr[cur_idx]
                    dy = y_bio_arr[lo:cur_idx] - y_bio_arr[cur_idx]
                    d = np.hypot(dx, dy)
                    rel = int(np.argmin(d))
                    next_idx = lo + rel

                # Evitar bucles
                if next_idx >= cur_idx:
                    next_idx = cur_idx - 1

                indices_ref.append(next_idx)
                cur_idx = next_idx

            # reconstruir camino en orden origen→meta
            indices_ref = indices_ref[::-1]
            return x_bio_arr[indices_ref], y_bio_arr[indices_ref]

        # -----------------------------------------------
        # 3) Criterio por densidad (histograma normalizado)
        #    – si densidad > threshold, aumenta ventana y reintenta
        # -----------------------------------------------
        janela = cfg.janela_init
        best_x_ref, best_y_ref = refine_once(janela)

        for _ in range(cfg.max_refinements):
            # densidad normalizada
            max_hx, max_hy = self.best_value_bioinspired_histograma(best_x_ref.tolist(), best_y_ref.tolist())
            density = max(max_hx, max_hy) / max(len(best_x_ref), 1)

            if density <= cfg.density_threshold:
                # camino suficientemente “limpio”
                break

            # aumenta ventana (hasta máximo) y vuelve a refinar
            janela = min(janela + 1, cfg.janela_max)
            best_x_ref, best_y_ref = refine_once(janela)

            # si no hay progreso (longitud 2 → ya no se puede adelgazar)
            if len(best_x_ref) <= 2:
                break

        # -----------------------------------------------
        # 4) Devolver camino refinado + camino base
        # -----------------------------------------------
        return best_x_ref.tolist(), best_y_ref.tolist(), x_bio_arr.tolist(), y_bio_arr.tolist()
