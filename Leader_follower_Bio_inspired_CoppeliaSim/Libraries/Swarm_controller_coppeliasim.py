""""
Swarm_controller.py

This code present four functions to swarm controller robot EVA/MARIA project, the first function called Swarm_Controller_Classic
showed a overview of clasic swarm controller see the Georgia Tech course; the second function called Swarm_Controller_PSO
present other way to controller swarm using the bio-inspired algorithm Particle Swarm Optimization (PSO); subsequently Swarm_positions function
is the upper controller to Swarm_Controller_PSO function and finally, Simulation_EVA function implement the controller offline on the EVA robot
within CoppeliaSim.

Author:
    Mario Andres  Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
Version:
    0.0.1 (beta)

Release Date:
    MAY 17, 2024

Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)
"""""

""""
math library is python property
EVA_Class_Lite is a library to execute the EVA robot within the CoppeliaSim
PSO_Algorithm is a library with the PSO algorithms to create the path and for each EVA robot
"""""

import math
import os
import time
import Libraries.EVA_Class_bioinspired as EVA_Class_bioinspired
import Libraries.Bioinspired_Algorithm as Bioinspired_Algorithm
import Libraries.sim as sim
import Libraries.Metricas_Formacion as MetricasFormacion
import ast
import csv
import numpy as np
import Libraries.Espacio_Libre as Espacio_Libre
import Libraries.Histogram_Neighbor as Histogram_Neighbor
import Libraries.ruido_sensores as ruido_sensores
import Libraries.Registro_Corrida as Registro_Corrida

### Where the trained Formation Selector lives. The weights are read from the
### campaign that produced them rather than copied into this file, so the vector
### in use can always be traced to a run, and retraining does not mean editing
### the controller.

### Anchored to this file, not to the working directory. A path starting with
### ".." resolves against wherever the script happens to be launched from: run
### from Leader_follower_Bio_inspired_CoppeliaSim it found the CSV, run from the
### repository root it looked one folder too high and reported that no weights
### had been trained. This module lives in Leader_follower.../Libraries, so the
### repository root is two levels up.

CARPETA_PESOS_SELECTOR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..",
    "Selector_Controller_Bio-inspired",
    "results_bio_inspired_selector_controller")

_PESOS_EN_CACHE = {}


def pesos_del_selector(algoritmo="PSO"):

    """
    Best weight vector of one training campaign.

    Best means the run with the lowest final loss, which is the rule
    evaluar_selector.py reports on. Cached: the control loop asks every step and
    parsing the CSV each time would cost more than the whole selector.

    Arguments:

        algoritmo (String) : PSO, MFO, CPO or MESSI

    Return:

        (List Float) = the 17 weights and biases
    """

    if algoritmo in _PESOS_EN_CACHE:
        return _PESOS_EN_CACHE[algoritmo]

    ruta = os.path.join(CARPETA_PESOS_SELECTOR,
                        "Formation_Selector_%s.csv" % algoritmo)

    if not os.path.isfile(ruta):
        raise SystemExit(
            "No trained weights for %s in %s.\n"
            "Train them first, from Selector_Controller_Bio-inspired:\n"
            "    python entrenar_selector.py --algoritmo %s --corridas 32"
            % (algoritmo, ruta, algoritmo))

    mejor_perdida = None
    mejores = None

    with open(ruta, newline='') as fh:

        for fila in csv.DictReader(fh):

            perdida = float(fila["Min_value_exp_%s" % algoritmo])

            if mejor_perdida is None or perdida < mejor_perdida:
                mejor_perdida = perdida
                mejores = ast.literal_eval(
                    fila["Weights_and_biases_%s" % algoritmo])

    _PESOS_EN_CACHE[algoritmo] = [float(v) for v in mejores]

    print("Formation Selector: %s weights, best run, loss %.3e"
          % (algoritmo, mejor_perdida))

    return _PESOS_EN_CACHE[algoritmo]


### ------------------------------------------------------------------ ###
###  Named constants (previously magic numbers scattered in the code)   ###
### ------------------------------------------------------------------ ###

PUERTO_COPPELIASIM = 19999   # Port opened by the remote API script inside the scene

NUM_ROBOTS = EVA_Class_bioinspired.NUM_ROBOTS  # Robots in the scene: SWARM_NUM_ROBOTS, three by default

DISTANCIA_FORMACION_M = 0.3  # Ideal spacing between neighbours in the formation (m)
### Neighbour distance above which a robot no longer belongs to the swarm.
###
### This is not a free parameter: a robot that falls outside it is declared
### independent, is given DERIVA_ROBOT_LIBRE_M as its whole command, and can never
### rejoin, because that drift does not move it toward anyone. So the radius has to
### cover the dispersion the mission itself imposes.
###
### The inspection stage is what imposes it. Sending each robot to its own machine
### point leaves the most isolated one 1.81 m from its nearest neighbour, only
### 0.19 m short of the old 2.0 m radius, so any lag during the next stage orphaned
### the tail robot: measured over 384 samples, 4.9 % of them sat above 2.0 m, and
### V0 crossed it in 8 % of samples, V3 in 17 %. The orphaned robot then stalled
### the path planner, which was asked to route it across a wall it had no reason
### to be behind.
###
### 3.5 m covers every dispersion actually observed, with margin: no sample of the
### 384 reached it. And it changes nothing in normal operation, where neighbours
### sit 0.3-1.5 m apart and were already inside the old radius.
###
### The add-new-agent variant keeps its own 2.0 m on purpose: there the radius is
### the joining criterion for a robot that starts outside the swarm, which is a
### different question from how much lag the swarm tolerates in its own members.

RADIO_ENJAMBRE_M = 3.5
DERIVA_ROBOT_LIBRE_M = -0.02 # Y step applied to a robot that does not belong to the swarm (m)

### PID gains of the orientation controller (see the VSSS pose control paper) ###
PID_KP = 0.8784
PID_KI = 0.0144
PID_KD = 0.0059
DELTA_T_S = 0.05             # Nominal PID sampling period (s)

DECIMALES_POSICION = 4       # Rounding applied to the follower target positions

### ------------------------------------------------------------------------ ###
###  Formation Selector: decoding of the neural network output                ###
###                                                                           ###
###  True  = the scheme the network was actually TRAINED with, and the one    ###
###          described in the paper: inputs normalised by NORMALIZACION_      ###
###          ENTRADAS, softmax over the three logits and argmax as decision.  ###
###          argmax indexes type_formation_base_data directly, so the output  ###
###          is always a valid formation.                                     ###
###                                                                           ###
###  False = the previous deployment scheme: raw inputs, an independent       ###
###          sigmoid per output neuron, round() to three bits and a lookup    ###
###          table. That table has gaps -- (0,1,1) is missing -- and can      ###
###          return code 4, which indexes past the end of a 3-item list.      ###
###          Kept only to reproduce results measured before this change.      ###
###                                                                           ###
###  The two schemes DO NOT agree: with the same PSO weights they select a    ###
###  different formation in all four zones of scenario 9.                     ###
### ------------------------------------------------------------------------ ###

SELECTOR_SOFTMAX = True
### Divisors applied to the three inputs before the network sees them. They are
### the arena dimensions, 100 m2 of floor and 10 m of span, and they must match
### AREA_MAX_M2 and VANO_MAX_M in Datos_Selector.py: the network was trained on
### inputs scaled that way, and a different divisor here would feed it numbers it
### has never seen. The previous value, 20 for the area, belonged to the old
### hand-written tables.

NORMALIZACION_ENTRADAS = [100.0, 10.0, 10.0]

### Start the simulation automatically after connecting. The scenes stop the  ###
### simulation when the last client disconnects, which would otherwise leave  ###
### every run reading positions from a stopped scene.                         ###
ARRANCAR_SIMULACION = True

### ------------------------------------------------------------------------ ###
###  Formation switching hysteresis                                           ###
###                                                                           ###
###  The zone a robot belongs to is decided by hard thresholds, so a robot     ###
###  sitting on a boundary crosses it back and forth and the selector answers  ###
###  a different formation on every step. Measured on scenario 1: the swarm    ###
###  alternated Line_y / n-gone on consecutive steps, so the target geometry   ###
###  never stayed still long enough for the robots to converge to it.          ###
###                                                                           ###
###  A new formation is now adopted only after the selector has proposed it    ###
###  PASOS_CONFIRMACION_FORMACION times in a row. 1 disables the hysteresis    ###
###  and restores the previous behaviour.                                      ###
### ------------------------------------------------------------------------ ###

PASOS_CONFIRMACION_FORMACION = 3

### Waypoints of the leader's route the selector looks ahead. Tied to the
### hysteresis on purpose: a switch is adopted PASOS_CONFIRMACION_FORMACION
### waypoints after it is first proposed, so asking about the space that far
### ahead makes the new formation take effect as the leader enters it. On the
### logged route of scenario_test_factory_1, 3 put the switch exactly where the
### corridor begins; 4 put it one waypoint early.

ANTICIPACION_SELECTOR_PUNTOS = PASOS_CONFIRMACION_FORMACION

### ------------------------------------------------------------------------ ###
###  Leaving a corridor: relax only once the whole swarm is out               ###
###                                                                           ###
###  The anticipated point is right for entering a narrow space: the swarm    ###
###  has to be in line before it gets there. It is wrong for leaving one. As  ###
###  soon as that point clears the corridor the selector proposes n-gone      ###
###  while the robots behind the leader are still inside, and the n-gone      ###
###  slots put them against the walls or on the far side of an obstacle.      ###
###  Measured on the manual run of scenario_test_factory_1 on 2026-09-13:     ###
###  EVA_0#0 scraped the block leaving the horizontal corridor, and at the    ###
###  exit of the vertical aisle EVA_0 was left under the central bar, with    ###
###  its slot on the other side, and never reached its inspection point.      ###
###                                                                           ###
###  Watching only the last robot is not enough. At that exit the last robot  ###
###  had already left the aisle below and the anticipated point had left it   ###
###  above, while the leader and the middle robot were still inside: the      ###
###  aisle is 1 m long, about the length of the swarm in Line_y.              ###
###                                                                           ###
###  A switch that tightens the formation (n-gone to a line, or one line to   ###
###  the other at a corner) is still decided at the anticipated point. A      ###
###  switch to n-gone is adopted only when the selector also answers n-gone   ###
###  at the measured position of every robot and at every waypoint of the    ###
###  leader's route from the last robot up to the anticipated point, so a     ###
###  short narrowing between two robots is not missed either.                 ###
### ------------------------------------------------------------------------ ###

RELAJAR_CON_TODO_EL_ENJAMBRE = True

### A robot stuck inside would otherwise hold the swarm in line indefinitely.
### Past this many waypoints of waiting the switch is adopted anyway, and the
### log says so. It has to sit well above a normal exit: replayed on the manual
### run of factory_1, the last robot needed exactly 10 waypoints to leave the
### horizontal corridor after n-gone was first confirmed, because it trails the
### leader by up to 1.3 m. A limit of 10 would have fired on a slightly slower
### run with that robot still inside.

ESPERA_MAXIMA_RELAJAR_PUNTOS = 20

### How far back along the leader's route a robot is looked for. Waypoints of
### scenario_test_factory_1 are about 0.2 m apart and the last robot was measured
### up to 1.3 m behind the leader, so 15 waypoints (about 3 m) leave margin
### without matching an earlier pass through the same place.

VENTANA_COLA_PUNTOS = 15

### Order of the robots in every position list, leader last ###

NOMBRES_ROBOTS = EVA_Class_bioinspired.nombres_de_robots(NUM_ROBOTS)

### ------------------------------------------------------------------------ ###
###  Formation Controller: cost function used to place the followers          ###
###                                                                           ###
###  V0 (CONTROL_2D = False) reproduces the original controller: one PSO call  ###
###     per axis, each minimising the distance to the FIRST neighbour only.    ###
###     That problem is |A - (B + step)|, convex and with a closed-form        ###
###     solution, so the optimizer has nothing to search for.                  ###
###                                                                           ###
###  V1..V4 (CONTROL_2D = True) optimise (dx, dy) together against EVERY       ###
###     neighbour inside the swarm radius, optionally penalising agents that   ###
###     come closer than DISTANCIA_SEGURIDAD_M. The repulsion term removes     ###
###     convexity, which is what justifies a population-based optimizer.       ###
###                                                                           ###
###  Ablation used in the paper:                                              ###
###     V1 : COHESION_GLOBAL = True , PESO_COLISION = 0                       ###
###     V2 : COHESION_GLOBAL = True , PESO_COLISION > 0                       ###
### ------------------------------------------------------------------------ ###

### Infrared ring: four proximity sensors per robot, mounted in a frontal fan.
### The mounting angles were measured from the scene; SIGNO_ANGULO_IR flips the
### sign convention in one place if the validation run shows it is inverted.

NOMBRES_SENSORES_IR = [["sensor%d_%s" % (s, nombre) for s in range(1, 5)] for nombre in NOMBRES_ROBOTS]

ANGULOS_IR_DEG = [55.0, 20.0, -15.0, -42.0]
SIGNO_ANGULO_IR = 1.0
### The threshold has to cover a whole step plus the safety margin
### (PASO_MAX_SEGUIDOR_M 0.40 + DISTANCIA_SEGURA_OBSTACULO_M 0.08), otherwise
### an obstacle sitting just outside it is invisible and a single full step
### lands inside it: at 0.30 m an obstacle 0.30 m away was not charged at all
### and the optimizer chose a 0.40 m step straight through it.
UMBRAL_IR_M = 0.50            # obstacles closer than this are charged

### Calibrated on the case that actually breaks a run: a robot facing a wall
### head-on, with all four sensors detecting. An earlier calibration used only the
### two middle sensors, understated the cost by about half, and let a follower get
### pinned against a wall while the swarm left.
###
### Safety no longer depends on this weight, which is now only about how smoothly
### the robot slows down; a step that would break the safety distance is rejected
### by the constraint inside coste_obstaculos_ir whatever the weight is.
###
### Measured head-on, step toward the leader (a clear path gives 0.40):
###   0.2 -> 0.45 m 0.380 | 0.35 m 0.276 | brakes too late, cuts the margin fine
###   0.5 -> 0.45 m 0.307 | 0.35 m 0.184 | 0.25 m 0.072 | 0.15 m 0.000
###   1.0 -> 0.45 m 0.126 | 0.35 m 0.014 | stalls while the obstacle is still far
###
### At 0.5 a robot recovering from a large lag and one already in formation brake
### almost identically, so the term does not single out the recovery phase, which
### is where the previous formulation cost the most.
PESO_OBSTACULOS = 0.5         # > 0 activates the infrared obstacle term (w3)
PESO_GIRO = 0.0               # > 0 activates the turning cost (w4)

CONTROL_2D = True             # switch to True to use the 2D controller
COHESION_GLOBAL = True        # False = only the first neighbour, as in V0
PESO_COHESION = 1.0
### Inter-agent separation, enforced as a hard constraint when PESO_COLISION > 0.
###
### The value is not a tuning knob: read from the scene, the EVA platform measures
### 0.081 m by 0.204 m, so it circumscribes a disc of 0.219 m and two robots closer
### than that can overlap depending on their relative orientation. Rounding up
### gives 0.22 m, which still leaves margin against the 0.30 m the linear
### formations command and the 0.42 m of the n-gon.
###
### The constraint was verified to bind exactly and to leave a swarm already in
### formation undisturbed: with cohesion pointing straight through a neighbour, the
### worst of nine optimizer runs stopped at 0.2200 m, and in formation the largest
### deviation from the unconstrained step was 0.019 m.
###
### Measured over the 2788 samples of the completed campaign, neighbours sat a
### median 0.64 m apart and only 1.1 % of samples fell below this distance, with a
### minimum of 0.136 m: those were genuine overlaps that the constraint prevents.

PESO_COLISION = 1.0           # > 0 activates the inter-agent constraint
DISTANCIA_SEGURIDAD_M = 0.22  # minimum centre-to-centre separation (m)


### ------------------------------------------------------------------------- ###
### Ablation overrides                                                          ###
### ------------------------------------------------------------------------- ###
###
### The four knobs above define the ablation variants, and editing the file by
### hand between runs is how a variant silently gets mislabelled. They can be set
### from the environment instead, so a batch of runs is reproducible from a script
### and the file always keeps the defaults the paper reports:
###
###     SWARM_CONTROL_2D=0 python main_coppeliasim.py          -> V0 baseline
###     SWARM_PESO_OBSTACULOS=0 python main_coppeliasim.py     -> V1, no obstacles
###
### Anything unset keeps the value written above.


def _leer_bool(nombre, por_defecto):
    """Reads a boolean override, accepting 0/1, true/false, yes/no."""

    bruto = os.environ.get(nombre)

    if bruto is None:
        return por_defecto

    return bruto.strip().lower() in ("1", "true", "yes", "si", "on")


def _leer_float(nombre, por_defecto):
    """Reads a float override, ignoring anything that does not parse."""

    bruto = os.environ.get(nombre)

    if bruto is None:
        return por_defecto

    try:
        return float(bruto)
    except ValueError:
        print(f"WARNING: {nombre}={bruto!r} is not a number; using {por_defecto}.",
              flush=True)
        return por_defecto


### Clearance is logged even when the obstacle term is off. Without this the
### variants that do not use the infrared ring produce no safety column, and the
### trade the obstacle term is supposed to make cannot be checked against anything.

MEDIR_HOLGURA = _leer_bool("SWARM_MEDIR_HOLGURA", True)

CONTROL_2D = _leer_bool("SWARM_CONTROL_2D", CONTROL_2D)
COHESION_GLOBAL = _leer_bool("SWARM_COHESION_GLOBAL", COHESION_GLOBAL)
PESO_OBSTACULOS = _leer_float("SWARM_PESO_OBSTACULOS", PESO_OBSTACULOS)
PESO_GIRO = _leer_float("SWARM_PESO_GIRO", PESO_GIRO)
PESO_COLISION = _leer_float("SWARM_PESO_COLISION", PESO_COLISION)

### A very large radius disables the abandonment rule entirely, which is
### what a swarm of permanent members wants: the "independent robot" state
### belongs to the add-new-agent variant, which keeps its own constant.

RADIO_ENJAMBRE_M = _leer_float("SWARM_RADIO_ENJAMBRE", RADIO_ENJAMBRE_M)

### SWARM_RELAJAR_TODO=0 restores relaxing on the leader's anticipated point alone ###

RELAJAR_CON_TODO_EL_ENJAMBRE = _leer_bool("SWARM_RELAJAR_TODO", RELAJAR_CON_TODO_EL_ENJAMBRE)

### Robot that starts outside the swarm in the incorporation experiment. It drives
### along its own route and joins the chain, as the tail, once a member is within
### RADIO_ENJAMBRE_M, the radius that already decides membership in the formation
### controller. Empty: every robot is a member from the start, as in the campaigns.

AGENTE_LIBRE = os.environ.get("SWARM_AGENTE_LIBRE", "").strip()

if AGENTE_LIBRE and AGENTE_LIBRE not in NOMBRES_ROBOTS[:-1]:
    raise ValueError("SWARM_AGENTE_LIBRE=%r must be a follower of %s" % (AGENTE_LIBRE, NOMBRES_ROBOTS))

### How far along its own route the free agent is sent at every step: one follower
### step. Moving from route point to route point it advanced about 0.15 m per step,
### less than the 0.2 m of the leader, and could not catch up with the swarm.

ANTICIPO_AGENTE_LIBRE_M = Bioinspired_Algorithm.PASO_MAX_SEGUIDOR_M

### Clearance kept from the scene objects by the route of the free agent: the reach
### of the reactive avoidance. Set points 0.20-0.25 m from the block were pushed off
### by the avoidance and left 0.16-0.17 m short, just outside the arrival radius, so
### every step of the lower corridor ran out of control iterations.

HOLGURA_RUTA_AGENTE_LIBRE_M = EVA_Class_bioinspired.INFLUENCIA_EVASION_M

### Distance to its slot beyond which the incorporated agent drives straight to the
### slot, as a follower close to its slot does in the regrouping. With bounded
### formation steps and the 0.15 m arrival radius it gained about 0.05 m per step
### on its slot and ended the stage 0.78 m behind it.

DISTANCIA_APROXIMACION_M = 2 * DISTANCIA_FORMACION_M

### Leader failure experiment. In the stage given by SWARM_FALLO_LIDER_ETAPA (0: no
### failure) the leader stops at SWARM_FALLO_LIDER_FRACCION of its route: its wheels
### are cut and it is left where it stands, as one more obstacle. Nothing is told to
### the swarm; it notices because the leader stops advancing along its route.

### The fraction is measured along the route of that stage. In stage 2 of factory_1
### half the route falls inside the 0.90 m corridor between the central block and the
### wall: a robot left standing there leaves gaps of 0.31 m and 0.37 m, and a robot is
### 0.22 m wide, so the swarm can only pass it with clearances of 0.04 to 0.07 m, below
### the hard margin of the avoidance. At 0.7 the leader stops where the corridor opens
### into the room, with 1.14 m of free width, and the takeover is what the run measures.

FALLO_LIDER_ETAPA = int(_leer_float("SWARM_FALLO_LIDER_ETAPA", 0))
FALLO_LIDER_FRACCION = _leer_float("SWARM_FALLO_LIDER_FRACCION", 0.7)

### Ablation of the Formation Selector. With SWARM_FORMACION_FIJA set to one of the
### formations the selector is bypassed and the swarm holds that formation everywhere,
### the regrouping slots included, so the benefit of choosing the formation can be
### measured against not choosing it. Empty (the default): the selector decides.

INDICE_FORMACION = {"n-gone": 0, "Line_x": 1, "Line_y": 2}

FORMACION_FIJA = os.environ.get("SWARM_FORMACION_FIJA", "").strip()

if FORMACION_FIJA and FORMACION_FIJA not in INDICE_FORMACION:
    raise ValueError("SWARM_FORMACION_FIJA=%r must be one of %s"
                     % (FORMACION_FIJA, list(INDICE_FORMACION)))

### Waypoints in a row without progress before the leader counts as failed, and the
### displacement below which it is not advancing. Waypoints of the leader route are
### 0.2 m apart, so a leader that is moving covers more than this on every one.

PASOS_DETECCION_FALLO = 2
AVANCE_MINIMO_LIDER_M = 0.05

### ------------------------------------------------------------------------ ###
###  Targets anchored on the step the neighbours ahead are commanded to take  ###
###                                                                           ###
###  In the five runs of scenario 1 neighbours settled 0.64 m apart where the ###
###  linear formations ask for 0.30 m, and the set points the PSO issued were ###
###  already that far apart. The targets were built from where each neighbour###
###  stood before moving, while all robots move at once: a follower chased    ###
###  the leader's previous waypoint (0.20 m of lag) and the position that     ###
###  neighbour stopped at, 0.147 m short of its own set point, so the steady  ###
###  spacing was d + 0.20 + 0.147 = 0.647 m.                                  ###
###                                                                           ###
###  Each neighbour ahead now counts at its measured position plus the step   ###
###  it is commanded to take in this same step, bounded like a follower step. ###
###  The inter-agent constraint is checked there too, since that is where the ###
###  teammate will be when both steps end. A neighbour that did not reach its ###
###  previous set point may be stuck, so it counts where it stands.           ###
###                                                                           ###
###  Replayed offline with the real PSO and the real reactive avoidance       ###
###  (pruebas_offline/probar_cadena_con_evasion.py): formation error 0.340 -> ###
###  0.002 m in Line_x, 0.328 -> 0.001 m in Line_y and 0.268 -> 0.002 m in    ###
###  n-gon. It needs the formation-phase teammate distances of               ###
###  EVA_Class_bioinspired (INFLUENCIA_COMPANERO_FORMACION_M): with the       ###
###  distances used for obstacles the followers are held back at 0.32 m and   ###
###  36 of 40 steps run out of iterations.                                    ###
### ------------------------------------------------------------------------ ###

OBJETIVOS_EN_PASO_ORDENADO = _leer_bool("SWARM_ANCLA_ORDENADA", True)
MARGEN_LLEGADA_ANCLA_M = 0.02

### Sense of the formation along each axis.
###
### The offsets are fixed to the world axes, so whether the followers trail the
### leader depends on the sense in which it moves. signal_formation used to be a
### single sign for both axes, inverted in main_coppeliasim.py only when a follower
### ended an inspection closer to the next goal than the leader. That rule never
### looked at the motion: it matched the reversal in scenario_test_factory_1 by
### coincidence, and in scenario_test_factory_6 it never fired, so in stages 3 and 4
### every formation target fell ahead of the leader (13 contacts and 37 missed
### waypoints in stage 3 of one run). Each axis is now mirrored by the sense in which
### the leader route advances along it over the stage; a displacement smaller than
### UMBRAL_SENTIDO_M keeps the previous sign, since along that axis the route does
### not advance and the sign of a few centimetres would be noise. In
### scenario_test_factory_1 this gives the same signs as the old rule in all four
### stages, checked on the logged runs.

SIGNO_POR_SENTIDO = _leer_bool("SWARM_SIGNO_SENTIDO", True)
UMBRAL_SENTIDO_M = 0.5


def signos_por_sentido(path_leader, signal_formation_previo=1, umbral=UMBRAL_SENTIDO_M):
    """"
    Sign of the X and Y formation offsets for a stage, from the leader route.

    Arguments:

        path_leader            (List)             = [x list, y list] of the route
        signal_formation_previo (Integer or Tuple) = signs of the previous stage
        umbral                 (Float)            = net displacement below which an
                                                    axis keeps its previous sign (m)

    Return:

        (Tuple Integer) = (sx, sy)
    """""
    signo_x, signo_y = MetricasFormacion.signos_formacion(signal_formation_previo)

    dx = path_leader[0][-1] - path_leader[0][0]
    dy = path_leader[1][-1] - path_leader[1][0]

    if dx > umbral:
        signo_x = 1
    elif dx < -umbral:
        signo_x = -1

    if dy > umbral:
        signo_y = 1
    elif dy < -umbral:
        signo_y = -1

    return (signo_x, signo_y)

### ------------------------------------------------------------------------ ###
###  Regrouping before the formation phase                                    ###
###                                                                           ###
###  Every stage after the first starts with the swarm scattered over the     ###
###  machines it has just inspected, and the formation phase has no planner   ###
###  for the followers: each one heads in a straight line for its slot, and a ###
###  machine in between can leave it where it is. On the run of 2026-09-13    ###
###  EVA_0#0 started stage 2 between two machines, stopped following the      ###
###  leader around the fourth waypoint, fell more than RADIO_ENJAMBRE_M behind ###
###  and was declared independent, so stages 3 and 4 would have started with  ###
###  the swarm split.                                                         ###
###                                                                           ###
###  Before the formation phase of every stage after the first, each follower ###
###  is now driven by the path planner to its slot around the leader's first  ###
###  waypoint, in the formation the selector gives for the start of the       ###
###  stage, while the leader holds its position.                              ###
### ------------------------------------------------------------------------ ###

REAGRUPAR_ANTES_DE_FORMACION = _leer_bool("SWARM_REAGRUPAR", True)

### Clearance a regroup slot keeps from every obstacle: above the planner's own
### margin (MARGEN_OBSTACULO_M, 0.2 m), inside which its cost has no gradient.

HOLGURA_REAGRUPAMIENTO_M = 0.25

### A route that starts inside that band cannot climb out of it, so a robot
### closer than this to an obstacle is routed from the nearest point that is
### not, and drives there first.

HOLGURA_ARRANQUE_PP_M = 0.22

### A follower already this close to its slot is sent straight to it ###

DISTANCIA_SIN_PLANIFICAR_M = 0.4

### Half the robot body, for checking that a straight segment is drivable ###

RADIO_ROBOT_M = 0.11

### Distance a regroup route keeps from the robots holding still while it runs.
### Bodies touch at 0.22 m; the robots follow the segments between waypoints
### only approximately, hence the margin.
###
### The other robots are not handed to the planner as obstacles. Tried first: its
### search is greedy, and at the start of stage 3 of factory_1 the slot of EVA_0
### lies in a pocket between the arena wall, the leader and the slot of EVA_0#0,
### so the route ran into the box of the leader and the planner spent its 50000
### steps there for minutes. Routes are planned against the scenario alone and
### the segments that pass too close to a robot are then bent around it.

DISTANCIA_PASO_ROBOTS_M = 0.35

### Extra rounds of MAX_ITER_WAYPOINT iterations granted at the last point of a
### route. Routes of 3 to 5 waypoints have segments of 2 m, longer than a robot
### covers in one round (about 1 m): in stage 1 of that same run EVA_0#0 was
### left 0.53 m short of its inspection point when its route ran out.

RONDAS_EXTRA_LLEGADA_MAX = 5

### Reactive avoidance in the phases that drive robots to points, regroup and
### inspection (see INFLUENCIA_EVASION_M in EVA_Class_bioinspired).
### SWARM_EVITACION=0 turns it off.

EVITACION_REACTIVA = _leer_bool("SWARM_EVITACION", True)

### The same avoidance while the followers keep formation. The PSO still chooses
### where each follower goes, with the same cost and constraints; this only bends
### the way there. Those constraints check the point a step ends at against where
### the other robots are, never the straight line to it, so a follower heading for
### a safe point could still brush the leader or a machine on the way: all three
### contacts of rep98 happened in this phase. The leader is left out, since it
### follows the planned route the formation is built on.
### SWARM_EVITACION_FORMACION=0 turns it off.

EVITACION_EN_FORMACION = _leer_bool("SWARM_EVITACION_FORMACION", True)


def simulacion_corriendo(clientID):
    """
    Whether the scene is actually simulating.

    The obvious check is wrong in a way that fails silently. simxGetInMessageInfo
    reports on the LAST MESSAGE RECEIVED, so on a fresh connection there is nothing
    to report and it answers -1 with a zeroed state; after a real exchange it
    answers 1, not the 0 that every other call in this API uses for success. Gating
    on "returnCode == 0" therefore reads a running simulation as stopped, which is
    why the automatic start never fired and runs began against a frozen scene.

    So the state word is only consulted after forcing an exchange, and its return
    code is deliberately ignored: the bit is the answer.

    Arguments:

        clientID (Integer) = remote API client

    Return:

        (Boolean) = True when the simulation is running
    """
    ### Forces a round trip, so the state word below refers to this instant ###

    sim.simxGetPingTime(clientID)

    _, estado_servidor = sim.simxGetInMessageInfo(
        clientID, sim.simx_headeroffset_server_state)

    return bool(estado_servidor & 1)


def handles_del_enjambre(clientID, nombres_cuerpos):
    """
    Every scene handle that belongs to one of the swarm robots.

    Why this is needed
    ------------------
    The infrared ring cannot tell a wall from a teammate, and the formation asks
    the robots to stand DISTANCIA_FORMACION_M apart, which is inside UMBRAL_IR_M.
    Left unfiltered, the obstacle term therefore charges a robot for being exactly
    where the formation wants it, and the swarm settles further apart than asked.

    Filtering by name does not work: a neighbour's ring sees shapes called 'Shape',
    'Cylinderi' or 'Spheret', none of which carry the robot name. So membership is
    resolved structurally, by walking each object up to its root.

    Arguments:

        clientID        (Integer)     = remote API client
        nombres_cuerpos (List String) = body name of each robot in the swarm

    Return:

        (Set Integer) = handles to ignore when reading the infrared ring
    """
    raices = set()

    for nombre in nombres_cuerpos:
        returnCode, handle = sim.simxGetObjectHandle(
            clientID, nombre, sim.simx_opmode_blocking)
        if returnCode == 0:
            raices.add(handle)

    if not raices:
        return set()

    returnCode, handles, _, _, _ = sim.simxGetObjectGroupData(
        clientID, sim.sim_appobj_object_type, 0, sim.simx_opmode_blocking)

    if returnCode != 0:
        return raices

    ### One parent lookup per object, done once per run. The alternative,
    ### asking again on every detection, would pay it inside the control loop.

    padre = {}

    for handle in handles:
        codigo, referencia = sim.simxGetObjectParent(
            clientID, handle, sim.simx_opmode_blocking)
        padre[handle] = referencia if codigo == 0 else -1

    del_enjambre = set()

    for handle in handles:

        actual = handle
        visitados = set()

        while actual not in (-1, None) and actual not in visitados:
            if actual in raices:
                del_enjambre.add(handle)
                break
            visitados.add(actual)
            actual = padre.get(actual, -1)

    return del_enjambre | raices


def leer_infrarrojos(clientID, handles_robot, umbral, handles_ignorar=None):
    """
    Free distance reported by one robot's infrared ring.

    Arguments:

        clientID      (Integer)      = remote API client
        handles_robot (List Integer) = the four sensor handles of this robot
        umbral        (Float)        = readings at or beyond this count as clear
        handles_ignorar (Set Integer) = objects that are not obstacles, typically
                                        the other robots of the swarm

    Return:

        (List Float) = distance per sensor, or None where nothing is in range
    """
    lecturas = []
    ignorar = handles_ignorar or set()

    for handle in handles_robot:

        if handle is None:
            lecturas.append(None)
            continue

        returnCode, detecta, punto, objeto, normal = sim.simxReadProximitySensor(
            clientID, handle, sim.simx_opmode_buffer)

        if returnCode != 0 or not detecta:
            lecturas.append(None)
            continue

        ### A teammate standing at its formation slot is not an obstacle ###

        if objeto in ignorar:
            lecturas.append(None)
            continue

        distancia = math.sqrt(punto[0] ** 2 + punto[1] ** 2 + punto[2] ** 2)
        lecturas.append(distancia if distancia < umbral else None)

    return lecturas


def objetivos_de_formacion(x_position_robot, y_position_robot, k,
                           optimum_x_aux, optimum_y_aux, radio=RADIO_ENJAMBRE_M,
                           solo_primer_vecino=False):
    """"
    Where robot k should be, according to each neighbour that constrains it.

    The formation offsets are defined as a chain (each robot relative to the one
    ahead of it), so the position of robot k relative to the leader is obtained by
    accumulating the offsets backwards:

        rel[n-1] = (0, 0)                        the leader
        rel[i]   = rel[i+1] - optimum[i]

    With those relative positions, the target that neighbour j imposes on robot k is

        objetivo = pos[j] + (rel[k] - rel[j])

    which for j = k+1 collapses to the original pos[k+1] - optimum[k].

    Arguments:

        x_position_robot, y_position_robot (List Float) = measured positions
        k                     (Integer)    = robot being controlled
        optimum_x_aux, optimum_y_aux (List Float) = per-robot formation offsets
        radio                 (Float)      = only neighbours closer than this count
        solo_primer_vecino    (Bool)       = True reproduces the V0 behaviour

    Return:

        (List Tuple) = one (x, y) target per constraining neighbour
    """""
    n = len(x_position_robot)

    ### Position of every robot relative to the leader ###

    rel_x = [0.0] * n
    rel_y = [0.0] * n

    for i in range(n - 2, -1, -1):
        rel_x[i] = rel_x[i + 1] - optimum_x_aux[i]
        rel_y[i] = rel_y[i + 1] - optimum_y_aux[i]

    objetivos = []

    for j in range(n):

        if j == k:
            continue

        ### Only neighbours ahead of k constrain it, as in the original chain ###

        if j < k:
            continue

        distancia = math.sqrt((x_position_robot[j] - x_position_robot[k]) ** 2 +
                              (y_position_robot[j] - y_position_robot[k]) ** 2)

        if distancia > radio:
            continue

        objetivos.append((x_position_robot[j] + (rel_x[k] - rel_x[j]),
                          y_position_robot[j] + (rel_y[k] - rel_y[j])))

        if solo_primer_vecino:
            break

    return objetivos


def log_progreso(etapa, total_etapas, paso, total_pasos, t_inicio, extra=""):
    """"
    Prints one progress line so a long run can be followed without guessing
    whether it is advancing or stuck.

    Arguments:

        etapa        (Integer) = Current stage (machine) being processed, 1-based
        total_etapas (Integer) = Total number of stages
        paso         (Integer) = Current step inside the stage, 1-based
        total_pasos  (Integer) = Total steps of the stage
        t_inicio     (Float)   = time.time() captured when the stage started
        extra        (String)  = Free text appended at the end of the line

    Return:

        none
    """""
    etapa_txt = f"stage {etapa}/{total_etapas}" if etapa is not None else "stage ?"
    print(f"[{etapa_txt}] step {paso:3d}/{total_pasos}  "
          f"t={time.time() - t_inicio:6.1f}s  {extra}", flush=True)


class Swarm_Controller:
    """""
    Swarm_controller class is the principal class to controller the EVA positions robots.
        __init___ =                 function to inicializate the global variables
        Swarm_Controller_Classic =  showed a overview of classic swarm controller see the Georgia Tech course
        Swarm_Controller_PSO =      present other way to controller swarm using the bioisnpired algorithm Particle Swarm Optimization (PSO)
        Swarm_positions function =  is the upper controller to Swarm_Controller_PSO function
        Simulation_EVA =            implement the controller offline on the EVA robot within CoppeliaSim.
    """""

    def __init__(self):

        """"
            Initializations global variables
            self.C = constant C value used on the Swarm_controller_Classic more information see the Georgia tech course
            self.W = constant W value used on the Swarm_controller_Classic more information see the Georgia tech course
        """""

        self.C = 0.004
        self.W = 0.06
        self.Tolerance = 0.3

        ### Formation-quality log, filled during Swarm_positions and exported by
        ### the caller. Measured from real positions, so it has no artificial cap.

        self.registro_formacion = MetricasFormacion.RegistroFormacion(NUM_ROBOTS)

        ### Filled by connect_EVA ###

        self.handles_ir = []
        self.handles_enjambre = set()
        self.handles_chasis = []

        ### Members of the swarm as physical indices in chain order, leader last.
        ### None until the first formation phase builds it (see AGENTE_LIBRE).

        self.miembros = None
        self.t_incorporacion = None
        self.incorporacion_en_tolerancia = False

        ### Robots whose wheels are cut, and the flag that asks main_coppeliasim.py
        ### for a new leader route once the leadership has been reassigned.

        self.detenidos = []
        self.replanificar_lider = False
        self.t_fallo = None
        self.t_deteccion = None

    def agente_libre_incorporado(self):
        """True when there is no free agent or it has already joined the swarm."""

        if not AGENTE_LIBRE:
            return True

        return self.miembros is not None and NOMBRES_ROBOTS.index(AGENTE_LIBRE) in self.miembros

    def connect_EVA(self):
        """""
        Function used to communicate with CoppeliaSim

            Arguments :

                EVA (Integer) = Name the robot to use

            Return : 

                clientID (Integer)   = ID of communication
                Motori   (Integer)   = Handle left motor
                Motord   (Integer)   = Handle right motor
                cuerpo   (Integer)   = Handle robot
        """""
        port = PUERTO_COPPELIASIM
        ### Select the EVA robot ###


        nombres = NOMBRES_ROBOTS

        ### Make the conexion with the coppeliaSim simulator ###

        sim.simxFinish(-1)
        clientID = sim.simxStart('127.0.0.1', port, True, True, 2000, 5)

        ### Fail fast: without a connection every later read silently returns 0.0 ###

        if clientID == -1:
            raise ConnectionError(
                f"No connection with CoppeliaSim on port {port}.\n"
                f"  - Open CoppeliaSim with the corresponding scene.\n"
                f"  - Press PLAY: the remote API server is started by a script\n"
                f"    of the scene and only listens while the simulation is RUNNING.\n"
                f"  - Check that port {port} is not taken by another process.")

        ### Get the EVA robot object and the motors (validating every handle) ###

        ### Left motor, right motor and body of every robot, in chain order ###

        nombres_objetos = [objeto for nombre in nombres
                           for objeto in ("motori_" + nombre, "motord_" + nombre, nombre)]

        handles = []
        objetos_no_encontrados = []

        for nombre in nombres_objetos:

            returnCode, handle = sim.simxGetObjectHandle(clientID, nombre, sim.simx_opmode_blocking)

            ### A returnCode != 0 or a null handle means the object is not in the scene ###

            if returnCode != 0 or handle == 0:
                objetos_no_encontrados.append(f"{nombre} (rc={returnCode}, handle={handle})")

            handles.append(handle)

        if objetos_no_encontrados:
            raise ValueError(
                "The scene loaded in CoppeliaSim does not contain these objects:\n  - "
                + "\n  - ".join(objetos_no_encontrados)
                + "\nCheck that the loaded scene is the right one and that the names match.")

        ### Warn when the simulation is not running: handles exist but nothing will move ###

        if not simulacion_corriendo(clientID):

            if ARRANCAR_SIMULACION:

                ### The scenes stop the simulation when the last client disconnects,
                ### so every reconnection finds it stopped. Start it here instead of
                ### requiring a manual PLAY between runs.

                sim.simxStartSimulation(clientID, sim.simx_opmode_blocking)
                time.sleep(1.5)

                if simulacion_corriendo(clientID):
                    print("Simulation started automatically.", flush=True)
                else:
                    print("WARNING: the simulation could not be started. Press PLAY in CoppeliaSim.", flush=True)
            else:
                print("WARNING: the CoppeliaSim simulation is NOT running (press PLAY). "
                      "The robots will not move and the positions read will not be valid.", flush=True)

        ### One (left motor, right motor, body) handle triple per robot ###

        robots = [tuple(handles[3 * i:3 * i + 3]) for i in range(len(nombres))]

        ### Infrared handles are kept on the instance instead of widening the
        ### return tuple, so no caller has to change. Streaming is primed here so
        ### that later reads are buffered and cost ~0 ms.

        self.handles_ir = []
        self.handles_chasis = [cuerpo for (_, _, cuerpo) in robots]

        for nombres_robot in NOMBRES_SENSORES_IR:

            handles_robot = []

            for nombre in nombres_robot:
                returnCode, handle = sim.simxGetObjectHandle(clientID, nombre, sim.simx_opmode_blocking)
                handles_robot.append(handle if returnCode == 0 else None)
                if returnCode == 0:
                    sim.simxReadProximitySensor(clientID, handle, sim.simx_opmode_streaming)

            self.handles_ir.append(handles_robot)

        for handle in self.handles_chasis:
            sim.simxGetObjectOrientation(clientID, handle, -1, sim.simx_opmode_streaming)

        if any(h is None for fila in self.handles_ir for h in fila):
            print("WARNING: infrared sensors are missing from the scene; the obstacle "
                  "term will stay inactive.", flush=True)

        ### Resolved once per run: without it the obstacle term charges a robot
        ### for the neighbour it is trying to keep formation with, because
        ### DISTANCIA_FORMACION_M (0.30 m) sits inside UMBRAL_IR_M (0.35 m).

        if PESO_OBSTACULOS > 0.0 or MEDIR_HOLGURA:
            self.handles_enjambre = handles_del_enjambre(clientID, list(nombres))
            print(f"Teammate filter: {len(self.handles_enjambre)} swarm "
                  f"handles excluded from the obstacle term.", flush=True)
        else:
            self.handles_enjambre = set()

        ### Send the handlers and the ID client ###

        return clientID, robots

    def Swarm_Controller_Classic(self, x_position_robot, y_position_robot, k, type_formation):
        """""
        Swarm_Controller_Classic =  showed a overview of classic swarm controller see the Georgia Tech course, today
        this function only can execute two formation, Line and Rendezvouse.

        Arguments: 
            x_position_robot (List float)   = X axis position of the all robots
            y_position_robot (List float)   = Y axis position of the all robots
            k                (Integer)      = current robot
            type_formation   (string)       = type of the formation

        Init Varibles :

            sum_weigths_x       = sum of the weigths this is, o W value multiplied by the distances [m] neighbor to robot [k]
                                and finally, multiplied by the error between axe X neighbor[m] to robot [k]
            sum_weigths_y       = sum of the weigths this is, o W value multiplied by the distances [m] neighbor to robot [k]
                                and finally, multiplied by the error between axe Y neighbor[m] to robot [k]
            upper_limit         = max error acepted within the swarm formation
            lower_limit         = min error acepted within the swarm formation
            Limit_Swarm         = threshold to indicate if the robot belongs to the swarm 
            condition_neighbor  = selecto two differents behaviors for the swarm if 0 applied the formation
                                if 1 not applied formation
            neighbor            = determine all the neighbors in the swarm
            sum_neighbor        = Variable to read all the possibles neighbors

        Return :
            pix_new (Float) = New X position for the current robot
            piy_new (Float) = New Y position for the current robot

        """""

        sum_weigths_x = 0
        sum_weigths_y = 0
        upper_limit = 20
        lower_limit = 10
        Limit_Swarm = 50
        condition_neighbor = 0
        neighbor = 0
        sum_neighbor = 0

        ### Select the type formation in this case Rendezvouse ###

        if type_formation == 'Rendezvouse':

            ### All posibles neighbors are read in this for ###

            for m in range(len(x_position_robot)):

                ### Distance between the robot [k] and yours neighborn [m] ##

                distance_Ne = (math.sqrt((x_position_robot[m] - x_position_robot[k]) ** 2 + (
                            y_position_robot[m] - y_position_robot[k]) ** 2))

                ### Selecto two differents W, when the robots are far the W is highs, when the robots are very near ###
                ### the W value is lower ###

                if distance_Ne > upper_limit:
                    W = self.W
                elif distance_Ne <= lower_limit:
                    W = -0.6
                else:
                    W = 0

                ### When the robot belogn to swarm the robot color is blue ###

                point_color = 'B'

                ### implement the weight equation for x and y axis more information see the Georgia Tech course ###

                sum_weigths_x = sum_weigths_x + W * distance_Ne * (x_position_robot[m] - x_position_robot[k])
                sum_weigths_y = sum_weigths_y + W * distance_Ne * (y_position_robot[m] - y_position_robot[k])

                ### implement the movement equation for x and y axis more information see the Georgia Tech course ###

                complement_x = self.C * (sum_weigths_x)
                complement_y = self.C * (sum_weigths_y)

        ### Select the type formation in this case Line ###

        elif (type_formation == 'Line'):

            ### In this case we have a leader, the leader is indepent to swarm, for this reason K is not applied in the
            ## latest position value

            if k < len(x_position_robot) - 1:

                ### This while is applied only the followers robots ###

                while sum_neighbor <= len(x_position_robot) - 1:

                    ### Distance between the robot [k] and your neighborn [k + neighbor + 1] just one neighborn ###

                    distance_Ne = (math.sqrt((x_position_robot[k + neighbor + 1] - x_position_robot[k]) ** 2 + (
                            y_position_robot[k + neighbor + 1] - y_position_robot[k]) ** 2))

                    ### if the neigborn belong the swarm ###

                    if distance_Ne > Limit_Swarm:
                        condition_neighbor = 0
                    else:
                        condition_neighbor = 1
                        neighbor_final = neighbor
                        break

                    ### update neighborn ###

                    neighbor = neighbor + 1
                    sum_neighbor = k + neighbor + 1

                ### if the robot not belong the swarm is a independent robot and is the red color ###

                if condition_neighbor == 0:

                    complement_x = 0.4
                    complement_y = -0.3
                    point_color = 'R'

                ### if the robot belong the swarm ###

                else:

                    ### Distance between the robot [k] and your neighborn [k + neighbor + 1] just one neighborn ###

                    distance_Ne = (math.sqrt((x_position_robot[k + neighbor_final + 1] - x_position_robot[k]) ** 2 + (
                            y_position_robot[k + neighbor_final + 1] - y_position_robot[k]) ** 2))

                    ### Selecto two differents W, when the robots are far the W is highs, when the robots are very near ###
                    ### the W value is lower ###

                    if distance_Ne > upper_limit and distance_Ne <= Limit_Swarm:
                        W = self.W

                    elif distance_Ne <= lower_limit:
                        W = -4
                    else:
                        W = 0

                    ### implement the weight equation for x and y axis more information see the Georgia Tech course ###

                    sum_weigths_x = sum_weigths_x + W * distance_Ne * (
                                x_position_robot[k + neighbor_final + 1] - x_position_robot[k])
                    sum_weigths_y = sum_weigths_y + W * distance_Ne * (
                                y_position_robot[k + neighbor_final + 1] - y_position_robot[k])

                    ### implement the movement equation for x and y axis more information see the Georgia Tech course ###

                    complement_x = self.C * (sum_weigths_x)
                    complement_y = self.C * (sum_weigths_y)
                    point_color = 'B'

            ### For the leader ###

            else:

                sum_weigths_x = 0
                sum_weigths_y = 0
                complement_x = self.C * (sum_weigths_x)
                complement_y = self.C * (sum_weigths_y)
                point_color = 'B'

        ### update the x and y positions robots ###

        pix_new = x_position_robot[k] + complement_x
        piy_new = y_position_robot[k] + complement_y

        ### send the news x and y positions robots ###

        return pix_new, piy_new, point_color

    def Swarm_Controller_Bioinspired(self, x_position_robot, y_position_robot, k, type_formation, AU_swarm, signal_formation,
                                     phi_robot=0.0, lecturas_ir=None):

        """""
        Swarm_Controller_Bioinspired =  present other way to controller swarm using the bioisnpired algorithm PSO, MFO, CPO and MESSI, today
        this function only can execute three formation, Line, triangle and square.

        Arguments: 

            x_position_robot (List float)   = X axis position of the all robots
            y_position_robot (List float)   = Y axis position of the all robots
            k                (Integer)      = current robot
            type_formation   (string)       = type of the formation

        Init Varibles :

            object_PSO_Controller   = PSO object with the bioinspired optimization functions
            value_x_line            = ideal X distance to neighbor 
            value_y_line            = ideal Y distance to neighbor 
            optimum_x_aux           = all the ideal distance values of the neighbors in the X axis
            optimum_y_aux           = all the ideal distance values of the neighbors in the X axis
            Limit_Swarm         = threshold to indicate if the robot belongs to the swarm 
            sum_neighbor            = variable to read all the followers robot
            neighbor                = determine all the neighbors in the swarm
            sum_neighbor            = Variable to read all the possibles neighbors

        Return :

            pix_new (Float) = New X position for the current robot
            piy_new (Float)= New Y position for the current robot
            point_color (Char) = robot colot 
        """""

        object_PSO_Controller = Bioinspired_Algorithm.PSO()
        object_MFO_Controller = Bioinspired_Algorithm.MFO()
        object_MESSI_Controller = Bioinspired_Algorithm.MESSI()
        object_CPO_Controller = Bioinspired_Algorithm.CPO()
        value_x_line = DISTANCIA_FORMACION_M
        value_y_line = DISTANCIA_FORMACION_M
        invert = 1
        optimum_x_aux = []
        optimum_y_aux = []
        Limit_Swarm = RADIO_ENJAMBRE_M
        sum_neighbor = 0
        error_swarm_x = 0
        error_swarm_y = 0
        neighbor = 0
        condition_neighbor = 0

        ### This code is execute just the followers robots ###

        if k < len(x_position_robot) - 1:

            ### Read all the neighbors robots ###

            while sum_neighbor <= len(x_position_robot) - 1:

                ### Distance between the robot [k] and your neighborn [k + neighbor + 1] just one neighborn ###

                distance_Ne = (math.sqrt((x_position_robot[k + neighbor + 1] - x_position_robot[k]) ** 2 + (
                        y_position_robot[k + neighbor + 1] - y_position_robot[k]) ** 2))

                ### if the neigborn belong the swarm ###

                if distance_Ne > Limit_Swarm:
                    condition_neighbor = 0
                else:
                    condition_neighbor = 1
                    neighbor_final = neighbor
                    break

                ### update neighborn ###

                neighbor = neighbor + 1
                sum_neighbor = k + neighbor + 1

        ### if the robot not belong the swarm is a independent robot and is the red color ###

        if condition_neighbor == 0:
            complement_x = 0
            complement_y = DERIVA_ROBOT_LIBRE_M
            point_color = 'g'

        ### if the robot belong the swarm ###

        else:

            ### Select type formation in this case square ###

            signo_x, signo_y = MetricasFormacion.signos_formacion(signal_formation)

            if type_formation == "n-gone":

                n = len(x_position_robot)

                ### Alternating zigzag for every swarm size. With three robots it is the
                ### isosceles triangle of the paper, 0.60 m wide and 0.30 m deep; with more
                ### robots the depth stays at 0.30 m and only the extent along the route
                ### grows, so the selector trained for three robots remains valid: in
                ### scenario_test_factory_1 every formation it chooses fits four robots
                ### (204 of 204 samples). The regular polygon used before for n != 3 placed
                ### absolute vertices as chain offsets and did not form a polygon.

                for j in range(n - 1):
                    if invert == 1:
                        optimum_x_aux.append(value_x_line * signo_x)
                        optimum_y_aux.append(-value_y_line * signo_y)
                    elif invert == -1:
                        optimum_x_aux.append(value_x_line * signo_x)
                        optimum_y_aux.append(value_y_line * signo_y)
                    invert = invert * (-1)

                optimum_y_aux.append(0)
                optimum_x_aux.append(0)
                optimum_x = optimum_x_aux[k]
                optimum_y = optimum_y_aux[k]

            ### Select type formation in this case Line ###

            elif type_formation == "Line_x":

                for j in range(len(x_position_robot) - 1):
                    optimum_x_aux.append(value_x_line * signo_x)

                    optimum_y_aux.append(0)

                optimum_y_aux.append(0)

                optimum_x_aux.append(0)

                optimum_x = optimum_x_aux[k]

                optimum_y = optimum_y_aux[k]


            elif type_formation == "Line_y":

                for j in range(len(x_position_robot) - 1):
                    optimum_x_aux.append(0)

                    optimum_y_aux.append(value_y_line * signo_y)

                optimum_y_aux.append(0)

                optimum_x_aux.append(0)

                optimum_x = optimum_x_aux[k]

                optimum_y = optimum_y_aux[k]

            ### Find the best movement to x and y axis using the differents bioinspired algorithms ###

            if CONTROL_2D:

                ### Both axes optimised together against every constraining
                ### neighbour, optionally repelling agents that come too close.
                ### See the CONTROL_2D block for the ablation variants.

                objetivos = objetivos_de_formacion(
                    x_position_robot, y_position_robot, k,
                    optimum_x_aux, optimum_y_aux,
                    radio=Limit_Swarm,
                    solo_primer_vecino=not COHESION_GLOBAL)

                complement_x, complement_y, error_swarm_x = object_PSO_Controller.PSO_Controller_2D(
                    x_position_robot, y_position_robot, k, objetivos,
                    peso_cohesion=PESO_COHESION,
                    peso_colision=PESO_COLISION,
                    distancia_seguridad=DISTANCIA_SEGURIDAD_M,
                    peso_obstaculos=PESO_OBSTACULOS,
                    peso_giro=PESO_GIRO,
                    phi_robot=phi_robot,
                    lecturas_ir=lecturas_ir,
                    angulos_ir=[math.radians(a) for a in ANGULOS_IR_DEG],
                    umbral_ir=UMBRAL_IR_M,
                    signo_angulo_ir=SIGNO_ANGULO_IR)

                error_swarm_y = error_swarm_x

            elif AU_swarm == 'PSO':

                complement_x, error_swarm_x = object_PSO_Controller.PSO_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_PSO_Controller.PSO_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'MFO':

                complement_x, error_swarm_x = object_MFO_Controller.MFO_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_MFO_Controller.MFO_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'MESSI':

                complement_x, error_swarm_x = object_MESSI_Controller.GOAT_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_MESSI_Controller.GOAT_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'CPO':

                complement_x, error_swarm_x = object_CPO_Controller.CPO_controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_CPO_Controller.CPO_controller(y_position_robot, optimum_y, k, neighbor_final)

            point_color = 'B'

        ### update the x and y positions robots ###

        pix_new = x_position_robot[k] + complement_x
        piy_new = y_position_robot[k] + complement_y

        ### send the news x and y positions robots ###

        return pix_new, piy_new, point_color

    def Swarm_positions(self, path_leader, type_formation_base_data, AU_swarm, AU_swarm_formation_controller,
                        select_scene, Position_x, Position_y, signal_formation,
                        etapa=None, total_etapas=None, ruta_agente_libre=None):
        """""
        Swarm_positions =  is the upper controller to Swarm_Controller_PSO function.

        Arguments:

            x_position_robot (List float)           = X axis position of the all robots
            y_position_robot (List float)           = Y axis position of the all robots
            path_leader      (List float)           = Path used in the leader robot
            type_formation_base_data   (string)     = type of the formation
            etapa            (Integer, optional)    = Current stage, only used for the progress log
            total_etapas     (Integer, optional)    = Total stages, only used for the progress log

        Init variables:

            EVA                     = EVA robot to use
            Historic_particles_x    = List with all robot position on the X axis
            Historic_particles_y    = List with all robot position on the Y axis
            point_color_hist        = List with all robot color blue belong the swarm, red not belong swarm
            stop                    = Iteration to wait the swarm formation
            Point_numbers           = number of iteration used on the simulation
            state                   = 0 for swarm and 1 for path planning

        return:

            Historic_particles_x (Float list)   = Positions in X axis for all robots
            Historic_particles_y (Float list)   = Positions in Y axis for all robots
            point_color_hist     (Float chart)  = Color positions for all robots

        """""
        EVA_Object = EVA_Class_bioinspired.EVA_robot()
        Position_End = [Position_x, Position_y]
        Historic_particles_x = []
        Historic_particles_real_x = []
        Historic_particles_y = []
        Historic_particles_real_y = []
        point_color_hist = []
        phid_ant = []
        phi_robot_ant = []
        iteration = 0
        Point_numbers = len(path_leader[0])
        # x = [0.3278, 0.0774, 0.0002]
        PID_Controller = [PID_KP, PID_KI, PID_KD]
        deltaT = DELTA_T_S
        state = 1
        t_inicio_etapa = time.time()

        print(f"--- Formation tracking: {Point_numbers} points of the leader route ---", flush=True)

        clientID, robots = self.connect_EVA()

        ### Get the position robots ###

        x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)

        x_position_robot_ideal = x_position_robot
        y_position_robot_ideal = y_position_robot

        ### Creat a matrix using all the robots ###

        for k in range(len(x_position_robot)):
            Historic_particles_x.append([])
            Historic_particles_y.append([])
            point_color_hist.append([])
            Historic_particles_real_x.append([])
            Historic_particles_real_y.append([])

        ### Members of the swarm (see AGENTE_LIBRE). Without a free agent every robot
        ### is a member, the member lists below are the full lists, and the formation
        ### is computed exactly as before. The free agent follows ruta_agente_libre
        ### until a member is within RADIO_ENJAMBRE_M, and then joins as the tail.

        if self.miembros is None:
            self.miembros = [i for i in range(len(robots)) if NOMBRES_ROBOTS[i] != AGENTE_LIBRE]

        libre = None

        if AGENTE_LIBRE and NOMBRES_ROBOTS.index(AGENTE_LIBRE) not in self.miembros:
            libre = NOMBRES_ROBOTS.index(AGENTE_LIBRE)

        punto_libre = 0

        ### Leader failure: where the leader stood at the end of the previous step,
        ### and how many steps in a row it has not advanced along its route.

        lider_previo = None
        pasos_sin_avance = 0

        ### Formation the swarm starts in. It used to be n-gone wherever the swarm
        ### was: in scenario_test_factory_1 it starts inside a 1.00 m aisle where the
        ### n-gon does not fit, and the switch to Line_y the selector then asked for
        ### made the robots rearrange inside the aisle, with the formation error
        ### jumping to 0.72 m on the third waypoint. The selector is asked at the
        ### start instead, at the same anticipated point the loop uses.

        indice_inicio = min(ANTICIPACION_SELECTOR_PUNTOS, Point_numbers - 1)

        formacion_inicial = self.Formation_controller(
            pesos_del_selector(AU_swarm), select_scene,
            path_leader[0][indice_inicio], path_leader[1][indice_inicio])

        ### The exit rule applies at the start too: a swarm that starts inside a
        ### corridor, with the anticipated point already out of it, is not put in
        ### n-gone. It starts in the formation the selector gives at the first
        ### place, from the last robot forward, where n-gone does not fit.

        if SELECTOR_SOFTMAX and RELAJAR_CON_TODO_EL_ENJAMBRE and formacion_inicial == 0:

            bloqueo = self.bloqueo_para_relajar(
                pesos_del_selector(AU_swarm), select_scene, path_leader, 0,
                indice_inicio, [x_position_robot[i] for i in self.miembros],
                [y_position_robot[i] for i in self.miembros],
                nombres=[NOMBRES_ROBOTS[i] for i in self.miembros])

            if bloqueo is not None:

                formacion_inicial = bloqueo[3]

                print(f"[formation] starting in {type_formation_base_data[formacion_inicial]}: "
                      f"n-gone does not fit at {bloqueo[0]} ({bloqueo[1]:.2f}, {bloqueo[2]:.2f})",
                      flush=True)

                Registro_Corrida.evento("arranque_retenido", lugar=bloqueo[0],
                                        x=round(bloqueo[1], 3), y=round(bloqueo[2], 3),
                                        formacion=type_formation_base_data[formacion_inicial])

        if SELECTOR_SOFTMAX:
            type_formation = type_formation_base_data[formacion_inicial]
        else:
            type_formation = type_formation_base_data[0]

        Registro_Corrida.evento("formacion_inicial", formacion=type_formation,
                                puntos_ruta_lider=Point_numbers)

        ### Hysteresis state for the formation switching (see the constant) ###

        ultima_propuesta = type_formation
        pasos_misma_propuesta = 0
        cambios_formacion = 0

        ### Waypoints a confirmed switch to n-gone has been held back because part
        ### of the swarm is still in a narrow space (see RELAJAR_CON_TODO_EL_ENJAMBRE)

        puntos_retenido = 0

        ### Set points of the previous step, to tell whether each robot followed its own ###

        consignas_previas = [None] * len(x_position_robot)

        ### For that use all the point numbers plus stop ###

        for k in range(Point_numbers):

            ### The leader only begin to move after k >= stop ###

            ### The leader is the last member of the chain, which is the last robot
            ### until one of them fails and the leadership is reassigned.

            lider = self.miembros[-1]

            x_position_robot_ideal[lider] = path_leader[0][k]
            y_position_robot_ideal[lider] = path_leader[1][k]

            ### Failure injected at a fraction of the route. The swarm is not told:
            ### from here on the wheels of this robot are simply held at zero.

            if (FALLO_LIDER_ETAPA and etapa == FALLO_LIDER_ETAPA and not self.detenidos
                    and k >= int(FALLO_LIDER_FRACCION * Point_numbers)):

                self.detenidos = [lider]
                self.t_fallo = time.time()

                print(f"[leader failure] step {k + 1}: the wheels of {NOMBRES_ROBOTS[lider]} are "
                      f"cut at ({x_position_robot[lider]:.2f}, {y_position_robot[lider]:.2f})",
                      flush=True)

                Registro_Corrida.evento(
                    "fallo_lider", robot=NOMBRES_ROBOTS[lider], paso=k + 1,
                    posicion=[round(x_position_robot[lider], 3),
                              round(y_position_robot[lider], 3)])

            ### Formation for this waypoint, decided once, from where the LEADER is
            ### about to be, and before either follower computes its target.
            ###
            ### It used to be decided inside the follower loop, at the position of
            ### the central robot, and that closed a loop in narrow corridors. In
            ### Line_y the central robot sits 0.30 m behind the leader. When the
            ### leader turned from the vertical aisle into the horizontal corridor
            ### of scenario_test_factory_1, that slot fell inside the block under
            ### the corridor, the point read as occupied, the selector reused the
            ### last valid descriptors, those of the vertical aisle, and kept
            ### proposing Line_y, which kept the slot inside the block. The swarm
            ### held the wrong formation for seven waypoints with both followers
            ### driven into the obstacle. The leader follows the planned path and
            ### does not depend on the formation, so its position cannot feed back.
            ###
            ### The hysteresis also used to count twice per waypoint, once per
            ### follower, and a switch could land between the two followers so that
            ### each drove to a different formation in the same step.
            ###
            ### Replayed on the route logged in that run, together with the initial
            ### formation set below the loop header: waypoints with a follower sent
            ### into an obstacle went from 9 to 0, and the switch to Line_x moved
            ### from waypoint 22 to waypoint 14, where the corridor begins.

            Registro_Corrida.paso(k + 1)

            indice_decision = min(k + ANTICIPACION_SELECTOR_PUNTOS, Point_numbers - 1)

            Pesos = pesos_del_selector(AU_swarm)

            formacion = self.Formation_controller(
                Pesos, select_scene,
                path_leader[0][indice_decision], path_leader[1][indice_decision])

            if SELECTOR_SOFTMAX:

                ### argmax indexes type_formation_base_data: 0 = n-gon,
                ### 1 = Line_x, 2 = Line_y.

                formacion_propuesta = type_formation_base_data[formacion]

                ### Hysteresis: adopt the proposal only once it has been
                ### repeated PASOS_CONFIRMACION_FORMACION waypoints in a row.

                if formacion_propuesta == type_formation:
                    pasos_misma_propuesta = 0
                    puntos_retenido = 0
                elif formacion_propuesta == ultima_propuesta:
                    pasos_misma_propuesta = pasos_misma_propuesta + 1
                else:
                    pasos_misma_propuesta = 1
                    puntos_retenido = 0

                ultima_propuesta = formacion_propuesta

                if pasos_misma_propuesta >= PASOS_CONFIRMACION_FORMACION:

                    adoptar = True

                    ### Leaving a corridor: n-gone waits until no robot, and no
                    ### stretch of route between them, is still in a narrow space.
                    ### The confirmation is kept while it waits, so the switch
                    ### lands on the first waypoint the swarm is out instead of
                    ### starting the count again.

                    if (RELAJAR_CON_TODO_EL_ENJAMBRE
                            and formacion_propuesta == type_formation_base_data[0]
                            and type_formation != type_formation_base_data[0]):

                        x_medido, y_medido = EVA_Object.Position_Robots(clientID, robots)

                        bloqueo = self.bloqueo_para_relajar(
                            Pesos, select_scene, path_leader, k, indice_decision,
                            [x_medido[i] for i in self.miembros],
                            [y_medido[i] for i in self.miembros],
                            nombres=[NOMBRES_ROBOTS[i] for i in self.miembros])

                        if bloqueo is not None and puntos_retenido < ESPERA_MAXIMA_RELAJAR_PUNTOS:

                            adoptar = False

                            if puntos_retenido == 0:
                                print(f"[formation] step {k + 1}: n-gone held back, "
                                      f"{bloqueo[0]} ({bloqueo[1]:.2f}, {bloqueo[2]:.2f}) "
                                      f"still in {type_formation_base_data[bloqueo[3]]}",
                                      flush=True)

                                Registro_Corrida.evento(
                                    "retencion_n_gone", lugar=bloqueo[0],
                                    x=round(bloqueo[1], 3), y=round(bloqueo[2], 3),
                                    formacion=type_formation_base_data[bloqueo[3]])

                            puntos_retenido = puntos_retenido + 1

                        elif bloqueo is not None:

                            print(f"[formation] step {k + 1}: n-gone adopted at the wait limit, "
                                  f"{puntos_retenido} waiting points with {bloqueo[0]} "
                                  f"still in {type_formation_base_data[bloqueo[3]]}",
                                  flush=True)

                            Registro_Corrida.evento("relajacion_por_tope",
                                                    puntos_espera=puntos_retenido,
                                                    lugar=bloqueo[0])

                        elif puntos_retenido > 0:

                            print(f"[formation] step {k + 1}: swarm clear, n-gone "
                                  f"adopted after {puntos_retenido} waiting points",
                                  flush=True)

                            Registro_Corrida.evento("relajacion_tras_espera",
                                                    puntos_espera=puntos_retenido)

                    if adoptar:

                        Registro_Corrida.evento(
                            "cambio_formacion", de=type_formation, a=formacion_propuesta,
                            lider=[round(path_leader[0][k], 3), round(path_leader[1][k], 3)])

                        type_formation = formacion_propuesta
                        pasos_misma_propuesta = 0
                        puntos_retenido = 0
                        cambios_formacion = cambios_formacion + 1

            elif formacion == 0:
                type_formation = type_formation_base_data[0]
            elif formacion == 1 or formacion == 3:
                type_formation = type_formation_base_data[1]
            elif formacion == 2:
                type_formation = type_formation_base_data[2]
            elif formacion == 4:
                type_formation = type_formation_base_data[4]

            ### Read all the robots ###

            Position = []

            ### Every robot, from the leader backwards: with three robots this is 2, 1, 0 ###

            for m in range(len(robots) - 1, -1, -1):


                x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)
                
                ### based on the current position (x,y) get the news position in x, y axis

                if m == libre:

                    ### Free agent: joins as the tail as soon as a member is within the
                    ### swarm radius; until then it drives along its own route.

                    ### A member is detected when it is within the swarm radius AND the
                    ### agent could drive to it in a straight line. With the radius alone,
                    ### in scenario_test_factory_1 the agent joined from the lower corridor
                    ### with the block between it and the swarm, and the formation, which
                    ### has no planner, held it under the block for the rest of the stage.

                    rectangulos_escena = self.rectangulos_de_la_escena(select_scene)

                    detectados = []

                    for i in self.miembros:

                        distancia = math.hypot(x_position_robot[i] - x_position_robot[m],
                                               y_position_robot[i] - y_position_robot[m])

                        if distancia <= RADIO_ENJAMBRE_M and self.segmento_libre(
                                rectangulos_escena, x_position_robot[m], y_position_robot[m],
                                x_position_robot[i], y_position_robot[i], RADIO_ROBOT_M):
                            detectados.append(distancia)

                    distancia_miembro = min(detectados) if detectados else None

                    if distancia_miembro is not None:

                        self.miembros = sorted(self.miembros + [m])
                        libre = None
                        self.t_incorporacion = time.time()

                        print(f"[incorporation] step {k + 1}: {NOMBRES_ROBOTS[m]} joins the swarm "
                              f"as the tail, {distancia_miembro:.2f} m from the nearest member in sight",
                              flush=True)

                        Registro_Corrida.evento(
                            "incorporacion", robot=NOMBRES_ROBOTS[m], paso=k + 1,
                            distancia_m=round(distancia_miembro, 3),
                            posicion=[round(x_position_robot[m], 3), round(y_position_robot[m], 3)])

                    elif ruta_agente_libre is not None:

                        while (punto_libre < len(ruta_agente_libre[0]) - 1 and
                               math.hypot(x_position_robot[m] - ruta_agente_libre[0][punto_libre],
                                          y_position_robot[m] - ruta_agente_libre[1][punto_libre])
                               <= ANTICIPO_AGENTE_LIBRE_M):
                            punto_libre = punto_libre + 1

                    if ruta_agente_libre is not None:
                        x_position_robot_ideal[m] = ruta_agente_libre[0][punto_libre]
                        y_position_robot_ideal[m] = ruta_agente_libre[1][punto_libre]
                    else:
                        x_position_robot_ideal[m] = x_position_robot[m]
                        y_position_robot_ideal[m] = y_position_robot[m]

                    Historic_particles_x[m].append(x_position_robot_ideal[m])
                    Historic_particles_y[m].append(y_position_robot_ideal[m])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])
                    point_color_hist[m].append('g')

                elif m in self.detenidos:

                    ### Wheels cut: the robot holds its own position as its set point,
                    ### so the others plan around it, and EVA does not drive it.

                    x_position_robot_ideal[m] = round(x_position_robot[m], DECIMALES_POSICION)
                    y_position_robot_ideal[m] = round(y_position_robot[m], DECIMALES_POSICION)

                    Historic_particles_x[m].append(x_position_robot_ideal[m])
                    Historic_particles_y[m].append(y_position_robot_ideal[m])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])
                    point_color_hist[m].append('k')

                elif m != lider and m in self.miembros:

                    ### Perception of robot m: heading and infrared ring. The ring
                    ### is read whenever clearance is being logged; the heading only
                    ### when a cost term actually needs it.

                    phi_robot_m = 0.0
                    lecturas_ir_m = None
                    holgura_m = None

                    ### Clearance is measured for every variant, so V0 and V1
                    ### have a safety column too; only the cost terms below decide
                    ### whether the readings also reach the optimizer.

                    if MEDIR_HOLGURA and m < len(self.handles_ir):

                        holgura_m = leer_infrarrojos(
                            clientID, self.handles_ir[m], UMBRAL_IR_M,
                            self.handles_enjambre)

                        self.registro_formacion.registrar_holgura(
                            etapa if etapa is not None else 0, k + 1,
                            m, holgura_m)

                    if CONTROL_2D and (PESO_OBSTACULOS > 0.0 or PESO_GIRO > 0.0):

                        if m < len(self.handles_chasis):
                            returnCode, orientacion = sim.simxGetObjectOrientation(
                                clientID, self.handles_chasis[m], -1, sim.simx_opmode_buffer)

                            ### EVA() adds pi to the chassis yaw to obtain the
                            ### direction of travel; the same correction applies here.

                            if returnCode == 0:
                                phi_robot_m = orientacion[2] + math.pi

                        if PESO_OBSTACULOS > 0.0 and m < len(self.handles_ir):

                            ### Reuse the reading taken just above when there is
                            ### one; asking the ring twice per step would double
                            ### the transport cost of the control loop.

                            if MEDIR_HOLGURA:
                                lecturas_ir_m = holgura_m
                            else:
                                lecturas_ir_m = leer_infrarrojos(
                                    clientID, self.handles_ir[m], UMBRAL_IR_M,
                                    self.handles_enjambre)

                            ### The optimizer works on what the ring reports, which
                            ### under SWARM_RUIDO is not the true clearance. The
                            ### clearance registered above stays clean, since it is
                            ### a metric of the run and not a perception of it.

                            lecturas_ir_m = ruido_sensores.distancias(lecturas_ir_m)

                    ### Where the neighbours ahead will stand when this step ends
                    ### (see OBJETIVOS_EN_PASO_ORDENADO). The leader's set point was
                    ### written at the top of the step, and those of the followers
                    ### ahead of m earlier in this loop, which runs from the front.
                    ### Robot m itself and the robots behind it keep their measured
                    ### positions.

                    x_plan = list(x_position_robot)
                    y_plan = list(y_position_robot)

                    if OBJETIVOS_EN_PASO_ORDENADO:

                        limite = Bioinspired_Algorithm.PASO_MAX_SEGUIDOR_M

                        for j in range(m + 1, len(x_position_robot)):

                            if consignas_previas[j] is None:
                                continue

                            if math.hypot(x_position_robot[j] - consignas_previas[j][0],
                                          y_position_robot[j] - consignas_previas[j][1]) > (
                                    EVA_Class_bioinspired.RADIO_LLEGADA_M + MARGEN_LLEGADA_ANCLA_M):
                                continue

                            x_plan[j] = x_position_robot[j] + max(-limite, min(limite, x_position_robot_ideal[j] - x_position_robot[j]))
                            y_plan[j] = y_position_robot[j] + max(-limite, min(limite, y_position_robot_ideal[j] - y_position_robot[j]))

                    ### Solved over the members only: the offsets, the neighbours and the
                    ### agent constraint belong to the chain the robot is part of ###

                    hueco = self.hueco_de_aproximacion(m, x_plan, y_plan, type_formation, signal_formation)

                    if hueco is not None:
                        x_new, y_new, point_color = hueco[0], hueco[1], 'B'
                    else:
                        x_new, y_new, point_color = self.Swarm_Controller_Bioinspired(
                            [x_plan[i] for i in self.miembros], [y_plan[i] for i in self.miembros],
                            self.miembros.index(m), type_formation, AU_swarm_formation_controller,
                            signal_formation, phi_robot=phi_robot_m, lecturas_ir=lecturas_ir_m)

                    ### Values of area xmax and ymax ###
                    ## if controller_topology == 'PSO':
                        # Pesos = [-0.03894, 0.4160, -0.4229, 0.1839, -0.6014, -0.3062, 0.9134, -0.2792]
                        # Pesos = [-0.00473, 0.3253, -0.3781, 0.0619, -0.8506,  0.2229, 0.2892,  0.3829] #Curva de convergencia 3 PSO

                    ## elif controller_topology == 'MFO':
                        # Pesos = [-7.4205, 15, 7.3856, 6.5875, -15, -15, 15, 3.1248]  # Curva de convergencia 3 MFO

                    ### The formation is decided once per waypoint, at the top of
                    ### the loop over k, from the leader's anticipated position.

                    ### save the follower robots values x and y ###

                    x_position_robot_ideal[m] = round(x_new, DECIMALES_POSICION)
                    y_position_robot_ideal[m] = round(y_new, DECIMALES_POSICION)
                    Historic_particles_x[m].append(x_position_robot_ideal[m])
                    Historic_particles_y[m].append(y_position_robot_ideal[m])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])
                    point_color_hist[m].append(point_color)

                ### save the leader robot values x and y ###

                elif m == lider:
                    Historic_particles_x[m].append(x_position_robot_ideal[lider])
                    Historic_particles_y[m].append(y_position_robot_ideal[lider])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])

                Position.insert(0, [x_position_robot_ideal[m], y_position_robot_ideal[m]])
                # EVA = m

            # ctf.EVA(x, deltaT, End_position)
            # _, _ = EVA_Object.EVA(Position, Position_End, EVA, 0, 0)
            # print(Position)
            # Position = [[1.3994, 1.1326], [1.6994, 1.2208], [2, 1.5]]

            ### Formation-quality sample, taken from the MEASURED positions and the
            ### formation active at this instant. Unlike the ideal-vs-real difference
            ### stored in the CSVs, this has no ceiling at the optimizer step limit.

            ### True poses, so that the sample measures the formation and not the
            ### perception noise of SWARM_RUIDO. Without noise these are the same
            ### numbers the controller used.

            x_metrica, y_metrica = getattr(EVA_Object, "ultimas_posiciones_reales",
                                           (x_position_robot, y_position_robot))

            self.registro_formacion.registrar(
                etapa if etapa is not None else 0, k + 1,
                [x_metrica[i] for i in self.miembros],
                [y_metrica[i] for i in self.miembros],
                type_formation, signal_formation, fase="formacion",
                nombres=[NOMBRES_ROBOTS[i] for i in self.miembros] if AGENTE_LIBRE else None)

            ### First step at which the link of the incorporated tail is within tolerance ###

            if self.t_incorporacion is not None and not self.incorporacion_en_tolerancia:

                enlace_cola = self.registro_formacion.muestras[-(len(self.miembros) - 1)]

                if enlace_cola["en_tolerancia"]:

                    self.incorporacion_en_tolerancia = True
                    segundos = time.time() - self.t_incorporacion

                    print(f"[incorporation] step {k + 1}: {AGENTE_LIBRE} holds its slot, "
                          f"{segundos:.1f} s after joining", flush=True)

                    Registro_Corrida.evento("incorporacion_en_formacion", robot=AGENTE_LIBRE,
                                            paso=k + 1, segundos=round(segundos, 1),
                                            error_m=enlace_cola["error"])

            ### Progress trace: stage, step, elapsed time, formation and leader target ###

            resumen_enlaces = self.registro_formacion.muestras[-(len(self.miembros) - 1):]
            error_actual = max(m["error"] for m in resumen_enlaces) if resumen_enlaces else 0.0

            log_progreso(etapa, total_etapas, k + 1, Point_numbers, t_inicio_etapa,
                         extra=f"formation={type_formation:<7} "
                               f"leader=({Position[-1][0]:6.2f}, {Position[-1][1]:6.2f})  "
                               f"e_form={error_actual:5.3f}m")

            ### The followers bend their way around obstacles and each other on the
            ### way to the points the PSO chose (see EVITACION_EN_FORMACION) ###

            phid_ant, phi_robot_ant = EVA_Object.EVA(PID_Controller, deltaT, Position, clientID, robots, state, iteration, phid_ant, phi_robot_ant,
                                                     rectangulos=self.rectangulos_de_la_escena(select_scene) if EVITACION_EN_FORMACION else None,
                                                     robots_evasion=range(len(Position) - 1),
                                                     en_formacion=True,
                                                     ignorar_llegada=([libre] if libre is not None else []) + self.detenidos,
                                                     detenidos=self.detenidos)
            consignas_previas = [list(p) for p in Position]
            iteration = iteration + 1

            ### Did the leader advance? Measured from its own position, so the swarm
            ### notices the failure by itself instead of being told about it.

            if FALLO_LIDER_ETAPA and lider in self.miembros:

                x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)

                avance = (math.hypot(x_position_robot[lider] - lider_previo[0],
                                     y_position_robot[lider] - lider_previo[1])
                          if lider_previo is not None else None)

                lider_previo = (x_position_robot[lider], y_position_robot[lider])

                if avance is not None and avance < AVANCE_MINIMO_LIDER_M:
                    pasos_sin_avance = pasos_sin_avance + 1
                else:
                    pasos_sin_avance = 0

                if pasos_sin_avance >= PASOS_DETECCION_FALLO and len(self.miembros) > 2:

                    ### The lead goes to the member closest to the one that fell, which
                    ### is the one that can carry on soonest; the rest keep their order.

                    caido = lider
                    candidatos = [i for i in self.miembros if i != caido]

                    nuevo = min(candidatos,
                                key=lambda i: math.hypot(x_position_robot[i] - x_position_robot[caido],
                                                         y_position_robot[i] - y_position_robot[caido]))

                    self.miembros = [i for i in candidatos if i != nuevo] + [nuevo]
                    self.t_deteccion = time.time()

                    retardo = self.t_deteccion - self.t_fallo if self.t_fallo else 0.0

                    print(f"[leader failure] step {k + 1}: {NOMBRES_ROBOTS[caido]} has not advanced "
                          f"for {pasos_sin_avance} waypoints; {NOMBRES_ROBOTS[nuevo]} takes the lead "
                          f"({retardo:.1f} s after the failure)", flush=True)

                    Registro_Corrida.evento(
                        "fallo_lider_detectado", robot=NOMBRES_ROBOTS[caido],
                        nuevo_lider=NOMBRES_ROBOTS[nuevo], paso=k + 1,
                        segundos=round(retardo, 1), pasos=pasos_sin_avance)

                    ### The rest of the stage is planned from where the new leader is ###

                    self.replanificar_lider = True

                    break

        ### A free agent still outside the swarm when the formation phase ends is
        ### gathered by the inspection and the regrouping that follow, so from the
        ### next stage on it is a member. Logged, because it did not join in motion.

        if libre is not None:

            print(f"[incorporation] {NOMBRES_ROBOTS[libre]} did not come within "
                  f"{RADIO_ENJAMBRE_M} m of the swarm in this formation phase", flush=True)

            Registro_Corrida.evento("incorporacion_no_lograda", robot=NOMBRES_ROBOTS[libre])

            self.miembros = sorted(self.miembros + [libre])

        ### Returns all the positions for each robot on the x and y axis ###

        return Historic_particles_x, Historic_particles_y, point_color_hist, Historic_particles_real_x, Historic_particles_real_y

    def Simulation_EVA(self, simple_path_machine_x, simple_path_machine_y,
                       etapa=None, total_etapas=None, etiqueta="inspeccion", Scene=None):

        """""
        Simulation_EVA = Implement the controller offline on the EVA robot within CoppeliaSim.

        Arguments :

            Position_x (Float List)  = Matriz with all robots positions in the X axis
            Position_y (Float List)  = Matriz with all robots positions in the Y axis
            EVA        (Integer)     = EVA robot
            etapa        (Integer, optional) = Current stage, only used for the progress log
            total_etapas (Integer, optional) = Total stages, only used for the progress log
            etiqueta     (String, optional)  = 'inspeccion' or 'reagrupamiento', for the log
            Scene        (String, optional)  = scenario key of Scenery.py; with it the
                                               robots go around obstacles and each other

        Return:

            none

        """""
        x = [PID_KP, PID_KI, PID_KD]
        deltaT = DELTA_T_S
        t_inicio_etapa = time.time()

        ### Obstacles for the reactive avoidance, None leaves it off ###

        rectangulos = (self.rectangulos_de_la_escena(Scene)
                       if EVITACION_REACTIVA and Scene is not None else None)

        clientID, robots = self.connect_EVA()

        EVA_Object = EVA_Class_bioinspired.EVA_robot()
        position_x_final = []
        position_y_final = []
        sel_robot = 0
        state = 1
        phid_ant = []
        phi_robot_ant = []
        iteration = 0
        step_init_r1 = 0
        step_init_r2 = 0
        step_init_r3 = 0

        max_length = max(len(robot) for robot in simple_path_machine_x)

        destino = "the machine points" if etiqueta == "inspeccion" else "the formation slots"

        ### Displayed name of the phase; etiqueta itself stays the internal identifier ###

        etiqueta_txt = {"inspeccion": "inspection", "reagrupamiento": "regrouping"}.get(etiqueta, etiqueta)

        print(f"--- {etiqueta_txt.capitalize()}: {max_length} points towards {destino} ---", flush=True)

        ### The routes of the robots are planned one by one, each ignoring
        ### the others, and they rarely have the same length. They used to be
        ### aligned at the END: a shorter route was padded at the start with its
        ### first point, so that robot stood still while the others set off and
        ### all of them arrived at the machine together.
        ###
        ### In open floor that only wastes a few steps. In a single-file corridor
        ### it makes robots collide: the robot with the longest route leaves first
        ### and its path runs straight through the spot where a robot with a
        ### shorter route is still waiting. Replaying the waypoints logged in
        ### scenario_test_factory_1 gave 6 steps in which one robot had to reach or
        ### cross the position of another inside the corridor with the old
        ### alignment, and 2 with this one, both on the first step when the two
        ### robots start moving at the same time.
        ###
        ### Routes are now aligned at the START: every robot sets off on the same
        ### step, and the ones whose route is shorter wait at their own final
        ### point. The price is that they no longer reach the machine at the same
        ### moment.

        for i in range(max_length):

            Registro_Corrida.paso(i + 1)

            ### Point of every route at this step; a route that already ended keeps its last point ###

            End_position = []

            for r in range(len(simple_path_machine_x)):
                indice = min(i, len(simple_path_machine_x[r]) - 1)
                End_position.append([simple_path_machine_x[r][indice], simple_path_machine_y[r][indice]])

            ### Progress trace: this stage used to run for minutes without printing anything ###

            log_progreso(etapa, total_etapas, i + 1, max_length, t_inicio_etapa,
                         extra=f"{etiqueta}  metas=" +
                               " ".join(f"({p[0]:5.2f},{p[1]:5.2f})" for p in End_position))

            phid_ant, phi_robot_ant = EVA_Object.EVA(x, deltaT, End_position, clientID, robots, state, iteration, phid_ant, phi_robot_ant, rectangulos=rectangulos, detenidos=self.detenidos)
            x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)
            iteration = iteration + 1

            if sel_robot == 1:
                position_x_final.extend(x_position_robot)
                position_y_final.extend(y_position_robot)
            else:
                position_x_final.append(x_position_robot)
                position_y_final.append(y_position_robot)

        ### Wait at the last point of every route until the robots are there.
        ###
        ### Each waypoint gets at most MAX_ITER_WAYPOINT control iterations, and the
        ### loop above ends when the longest route runs out, whether or not the
        ### robots have arrived. A long last segment then leaves a robot short of
        ### its goal: in stage 1 of scenario_test_factory_1, EVA_0#0 stopped 0.53 m
        ### before its inspection point, on a route of 3 waypoints whose middle
        ### segment was 2.1 m long.

        finales = [[simple_path_machine_x[r][-1], simple_path_machine_y[r][-1]]
                   for r in range(len(simple_path_machine_x))]

        for ronda in range(RONDAS_EXTRA_LLEGADA_MAX + 1):

            x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)

            restantes = [math.hypot(x_position_robot[r] - finales[r][0],
                                    y_position_robot[r] - finales[r][1])
                         for r in range(len(finales))]

            if max(restantes) < EVA_Class_bioinspired.RADIO_LLEGADA_M:
                break

            resumen = ", ".join(f"{NOMBRES_ROBOTS[r]} at {d:.2f} m" for r, d in enumerate(restantes))

            if ronda == RONDAS_EXTRA_LLEGADA_MAX:
                print(f"[{etiqueta_txt}] after {RONDAS_EXTRA_LLEGADA_MAX} extra rounds not all robots "
                      f"arrived: {resumen}", flush=True)

                Registro_Corrida.evento("llegada_incompleta",
                                        distancias_m=[round(d, 3) for d in restantes])
                break

            print(f"[{etiqueta_txt}] waiting at the final point, round {ronda + 1}/"
                  f"{RONDAS_EXTRA_LLEGADA_MAX}: {resumen}", flush=True)

            Registro_Corrida.evento("espera_punto_final", ronda=ronda + 1,
                                    distancias_m=[round(d, 3) for d in restantes])

            phid_ant, phi_robot_ant = EVA_Object.EVA(x, deltaT, finales, clientID, robots, state, iteration, phid_ant, phi_robot_ant, rectangulos=rectangulos, detenidos=self.detenidos)
            iteration = iteration + 1

        ### Where every robot ended, against the point it was sent to ###

        Registro_Corrida.llegadas(finales, restantes, ronda,
                                  EVA_Class_bioinspired.RADIO_LLEGADA_M)

        return position_x_final, position_y_final

    def holgura_a_obstaculos(self, rectangulos, x, y):

        """"
        Distance from a point to the nearest obstacle, zero inside one.

        Arguments:

            rectangulos (List Tuple) : obstacles as (x0, x1, y0, y1)
            x, y        (Float)      : point, in metres

        Return:

            (Float) = clearance in metres

        """""

        return min(math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))
                   for x0, x1, y0, y1 in rectangulos)

    def segmento_libre(self, rectangulos, xa, ya, xb, yb, holgura, paso=0.05):

        """"
        Whether a disc of radius 'holgura' slides from a to b without touching an obstacle.

        Return:

            (Bool) = True when every sample along the segment keeps that clearance

        """""

        muestras = max(1, int(math.hypot(xb - xa, yb - ya) / paso))

        return all(self.holgura_a_obstaculos(rectangulos, xa + (xb - xa) * i / muestras,
                                             ya + (yb - ya) * i / muestras) >= holgura
                   for i in range(muestras + 1))

    def puesto_libre(self, rectangulos, x_nominal, y_nominal, x_ancla, y_ancla,
                     ocupados, holgura, holgura_segmento=RADIO_ROBOT_M):

        """"
        A usable position close to a nominal one, searched in square rings of 5 cm.

        Usable means clear of every obstacle by 'holgura', at least a formation
        spacing away from the positions already taken, and joined to the anchor by
        a straight segment the robot body fits along, so that a slot on the far
        side of a machine is not accepted just because it is free.

        Arguments:

            rectangulos          (List Tuple) : obstacles as (x0, x1, y0, y1)
            x_nominal, y_nominal (Float)      : position wanted
            x_ancla, y_ancla     (Float)      : point it must be reachable from
            ocupados             (List Tuple) : positions already assigned
            holgura              (Float)      : clearance the position keeps, m
            holgura_segmento     (Float)      : clearance along the segment, m

        Return:

            (Float, Float) = the position, or None when nothing within 2 m works

        """""

        paso = 0.05

        for anillo in range(0, 41):

            candidatos = [(x_nominal + i * paso, y_nominal + j * paso)
                          for i in range(-anillo, anillo + 1)
                          for j in range(-anillo, anillo + 1)
                          if max(abs(i), abs(j)) == anillo]

            candidatos.sort(key=lambda c: math.hypot(c[0] - x_nominal, c[1] - y_nominal))

            for px, py in candidatos:

                if not (0.0 < px < 10.0 and 0.0 < py < 10.0):
                    continue

                if self.holgura_a_obstaculos(rectangulos, px, py) < holgura:
                    continue

                if any(math.hypot(px - ox, py - oy) < DISTANCIA_FORMACION_M - 1e-6
                       for ox, oy in ocupados):
                    continue

                if not self.segmento_libre(rectangulos, x_ancla, y_ancla, px, py, holgura_segmento):
                    continue

                return round(px, 3), round(py, 3)

        return None

    def rodear_robots(self, rectangulos, ruta_x, ruta_y, robots):

        """"
        Bends a route around the robots that hold still while it runs.

        Every segment that comes closer to a robot than DISTANCIA_PASO_ROBOTS_M,
        and closer than its own two ends already are, is split at a point pushed
        out from that robot to that distance, provided the point and the two new
        segments are clear of the scenario. Both halves are checked again, a few
        levels deep. The ends are left alone: a slot one formation spacing from a
        neighbour is meant to be that close.

        Arguments:

            rectangulos    (List Tuple) : obstacles as (x0, x1, y0, y1)
            ruta_x, ruta_y (Float list) : route, starting where the robot is
            robots         (List Tuple) : positions of the robots holding still

        Return:

            (List, List) = the route with its detour points

        """""

        puntos = list(zip(ruta_x, ruta_y))
        resultado = [puntos[0]]

        for a, b in zip(puntos, puntos[1:]):
            resultado.extend(self.tramo_rodeando(rectangulos, a, b, robots, 4)[1:])

        return [p[0] for p in resultado], [p[1] for p in resultado]

    def tramo_rodeando(self, rectangulos, a, b, robots, profundidad):

        """"
        One segment of rodear_robots, returned as the list of points from a to b.
        """""

        (ax, ay), (bx, by) = a, b

        peor = None

        for rx, ry in robots:

            dx, dy = bx - ax, by - ay
            largo2 = dx * dx + dy * dy
            t = 0.0 if largo2 == 0.0 else max(0.0, min(1.0, ((rx - ax) * dx + (ry - ay) * dy) / largo2))
            cx, cy = ax + t * dx, ay + t * dy
            d = math.hypot(rx - cx, ry - cy)

            umbral = min(DISTANCIA_PASO_ROBOTS_M, math.hypot(rx - ax, ry - ay),
                         math.hypot(rx - bx, ry - by)) - 0.01

            if d < umbral and (peor is None or d < peor[0]):
                peor = (d, rx, ry, cx, cy)

        if peor is None or profundidad == 0:
            return [a, b]

        d, rx, ry, cx, cy = peor

        if d > 1e-6:
            direcciones = [((cx - rx) / d, (cy - ry) / d)]
        else:
            largo = math.hypot(bx - ax, by - ay)
            direcciones = [(-(by - ay) / largo, (bx - ax) / largo)]

        ### The side the segment already passes on first, then the other one ###

        direcciones.append((-direcciones[0][0], -direcciones[0][1]))

        holgura_segmento = min(RADIO_ROBOT_M,
                               0.9 * self.holgura_a_obstaculos(rectangulos, ax, ay),
                               0.9 * self.holgura_a_obstaculos(rectangulos, bx, by))

        for ux, uy in direcciones:

            px = rx + ux * DISTANCIA_PASO_ROBOTS_M * 1.05
            py = ry + uy * DISTANCIA_PASO_ROBOTS_M * 1.05

            if self.holgura_a_obstaculos(rectangulos, px, py) < HOLGURA_ARRANQUE_PP_M:
                continue

            if any(math.hypot(px - ox, py - oy) < DISTANCIA_PASO_ROBOTS_M for ox, oy in robots):
                continue

            if not (self.segmento_libre(rectangulos, ax, ay, px, py, holgura_segmento)
                    and self.segmento_libre(rectangulos, px, py, bx, by, holgura_segmento)):
                continue

            p = (round(px, 3), round(py, 3))

            primera = self.tramo_rodeando(rectangulos, a, p, robots, profundidad - 1)
            segunda = self.tramo_rodeando(rectangulos, p, b, robots, profundidad - 1)

            return primera + segunda[1:]

        return [a, b]

    def planificar_reagrupamiento(self, path_leader, x_medido, y_medido, type_formation_base_data,
                                  AU_swarm, AU_path_planning, select_function, select_scene,
                                  square_value_x, square_value_y, signal_formation):

        """"
        Routes that bring every follower to its slot around the leader's first waypoint.

        Kept apart from the execution so it can be checked without the simulator.

        The formation is the one the selector gives at the anticipated point of the
        new route, the point the formation phase starts from. Each slot is that
        formation's offset from the leader's first waypoint, moved to a usable
        position when it falls on or near an obstacle or cannot be reached from the
        leader in a straight line.

        Arguments:

            path_leader              (List)       : [x list, y list] of the leader's new route
            x_medido, y_medido       (Float list) : measured positions, leader last
            type_formation_base_data (List)       : formation names by selector index
            AU_swarm                 (String)     : algorithm of the trained selector
            AU_path_planning         (String)     : algorithm of the path planner
            select_function          (String)     : fitness function of the planner
            select_scene             (String)     : scenario key of Scenery.py
            square_value_x, square_value_y (List) : objects of the scenario
            signal_formation         (Integer)    : +1 / -1

        Return:

            (List, String) = the moves, one per follower in the order they run, each
                             a (routes x, routes y) pair for Simulation_EVA with
                             the other robots holding at a single point; and the
                             formation the slots belong to

        """""

        rectangulos = self.rectangulos_de_la_escena(select_scene)

        ### Only the members take a slot in the formation. A robot outside the swarm,
        ### such as a leader that failed, stays where it is and is avoided like any
        ### other obstacle. Without a free agent and without a failure every robot is
        ### a member, and the slots are the ones the closed campaigns used.

        total = len(x_medido)
        miembros = self.miembros if self.miembros is not None else list(range(total))
        n = len(miembros)

        x_lider = path_leader[0][0]
        y_lider = path_leader[1][0]

        indice = min(ANTICIPACION_SELECTOR_PUNTOS, len(path_leader[0]) - 1)

        formacion = self.formacion_en_punto(pesos_del_selector(AU_swarm), select_scene,
                                            path_leader[0][indice], path_leader[1][indice])

        nombre_formacion = type_formation_base_data[formacion if formacion is not None else 0]

        ### Position of every robot relative to the leader, accumulated along the
        ### chain of offsets exactly as objetivos_de_formacion does ###

        offsets_x, offsets_y = MetricasFormacion.offsets_formacion(nombre_formacion, n, signal_formation)

        rel_x = [0.0] * n
        rel_y = [0.0] * n

        for i in range(n - 2, -1, -1):
            rel_x[i] = rel_x[i + 1] - offsets_x[i]
            rel_y[i] = rel_y[i + 1] - offsets_y[i]

        print(f"--- Regrouping: {nombre_formacion} around ({x_lider:.2f}, {y_lider:.2f}) ---",
              flush=True)

        ### Slots first, from the follower next to the leader outwards, so the
        ### nearer slot is settled first and the other keeps its spacing from it ###

        puestos = [None] * n
        puestos[-1] = (x_lider, y_lider)
        ocupados = [(x_lider, y_lider)]

        for i in range(n - 2, -1, -1):

            puesto = self.puesto_libre(rectangulos, x_lider + rel_x[i], y_lider + rel_y[i],
                                       x_lider, y_lider, ocupados, HOLGURA_REAGRUPAMIENTO_M)

            if puesto is None:

                print(f"WARNING: no free slot for {NOMBRES_ROBOTS[miembros[i]]} near "
                      f"({x_lider + rel_x[i]:.2f}, {y_lider + rel_y[i]:.2f}); it stays where it is",
                      flush=True)

                Registro_Corrida.evento("reagrupamiento_sin_puesto", robot=NOMBRES_ROBOTS[miembros[i]],
                                        puesto_nominal=[round(x_lider + rel_x[i], 3),
                                                        round(y_lider + rel_y[i], 3)])

                puesto = (x_medido[miembros[i]], y_medido[miembros[i]])

            puestos[i] = puesto
            ocupados.append(puesto)

        ### Then one follower at a time, in the same order, the rest holding still.
        ### The planner only knows the scenario, and a route to a slot on the far
        ### side of the leader runs straight through it: checked at the start of
        ### stage 3 of factory_1, both routes crossed the leader's position. Each
        ### route is therefore bent around the robots standing still during its
        ### move (see DISTANCIA_PASO_ROBOTS_M): the leader and the followers
        ### already regrouped at their slots, the rest where they are now.

        planificador = Histogram_Neighbor.Histograma_Neighbor()
        paso_pp = Histogram_Neighbor.PASO_MAX_PP_SEGUIDOR_M

        actuales = [(x_medido[miembros[r]], y_medido[miembros[r]]) for r in range(n)]
        actuales[-1] = (x_lider, y_lider)

        ### Robots outside the swarm hold their position and are avoided like the rest ###

        fuera = [(x_medido[j], y_medido[j]) for j in range(total) if j not in miembros]

        movimientos = []

        for i in range(n - 2, -1, -1):

            otros = [actuales[r] for r in range(n) if r != i] + fuera

            puesto = puestos[i]

            distancia = math.hypot(actuales[i][0] - puesto[0], actuales[i][1] - puesto[1])

            if distancia <= DISTANCIA_SIN_PLANIFICAR_M:

                ruta_x = [puesto[0]]
                ruta_y = [puesto[1]]

            else:

                x_salida, y_salida = actuales[i]

                holgura_actual = self.holgura_a_obstaculos(rectangulos, x_salida, y_salida)

                if holgura_actual < HOLGURA_ARRANQUE_PP_M:

                    salida = self.puesto_libre(
                        rectangulos, x_salida, y_salida, x_salida, y_salida, [],
                        HOLGURA_ARRANQUE_PP_M,
                        holgura_segmento=0.9 * min(RADIO_ROBOT_M, holgura_actual))

                    if salida is not None:
                        x_salida, y_salida = salida

                ruta_x, ruta_y, _x_bio, _y_bio = planificador.best_neighbor(
                    [x_salida], [y_salida], [[puesto[0]]], [[puesto[1]]],
                    square_value_x, square_value_y, 0, AU_path_planning,
                    paso_pp, -paso_pp, select_function, select_scene, max_janela=24)

                ruta_x = list(ruta_x)
                ruta_y = list(ruta_y)

                falta = math.hypot(ruta_x[-1] - puesto[0], ruta_y[-1] - puesto[1])

                if falta > EVA_Class_bioinspired.RADIO_LLEGADA_M:
                    print(f"WARNING: the regrouping route of {NOMBRES_ROBOTS[miembros[i]]} ends "
                          f"{falta:.2f} m from its slot", flush=True)

                    Registro_Corrida.evento("reagrupamiento_ruta_incompleta",
                                            robot=NOMBRES_ROBOTS[miembros[i]], falta_m=round(falta, 3))

            ### From where the robot is, so the first leg is checked too ###

            puntos_planificados = len(ruta_x) + 1

            ruta_x, ruta_y = self.rodear_robots(rectangulos, [actuales[i][0]] + ruta_x,
                                                [actuales[i][1]] + ruta_y, otros)

            ### Everyone else holds where they stand during this move ###

            rutas_x = [[x_medido[j]] for j in range(total)]
            rutas_y = [[y_medido[j]] for j in range(total)]

            for r in range(n):
                rutas_x[miembros[r]] = [actuales[r][0]]
                rutas_y[miembros[r]] = [actuales[r][1]]

            rutas_x[miembros[i]] = ruta_x
            rutas_y[miembros[i]] = ruta_y

            movimientos.append((rutas_x, rutas_y))

            print(f"   {NOMBRES_ROBOTS[miembros[i]]}: from ({actuales[i][0]:.2f}, {actuales[i][1]:.2f}) to "
                  f"({puesto[0]:.2f}, {puesto[1]:.2f}), {distancia:.2f} m, "
                  f"route of {len(ruta_x)} points ({len(ruta_x) - puntos_planificados} of detour "
                  f"around other robots)", flush=True)

            Registro_Corrida.evento(
                "reagrupamiento_movimiento", robot=NOMBRES_ROBOTS[miembros[i]], formacion=nombre_formacion,
                desde=[round(actuales[i][0], 3), round(actuales[i][1], 3)],
                hasta=[round(puesto[0], 3), round(puesto[1], 3)],
                distancia_m=round(distancia, 3), puntos_ruta=len(ruta_x),
                puntos_desvio=len(ruta_x) - puntos_planificados)

            actuales[i] = puesto

        return movimientos, nombre_formacion

    def ruta_con_holgura(self, rectangulos, ruta_x, ruta_y, holgura):

        """"
        Route points moved clear of the scene objects by 'holgura' where possible.

        A point already clear is kept. Otherwise the nearest usable position is
        searched with puesto_libre, reachable in a straight line from the previous
        point of the new route; a point with no such position within 2 m is kept.

        Arguments:

            rectangulos    (List Tuple) : obstacles as (x0, x1, y0, y1)
            ruta_x, ruta_y (Float list) : route as planned
            holgura        (Float)      : clearance wanted, m

        Return:

            (Float list, Float list) = the route with its points moved
        """""

        nueva_x = []
        nueva_y = []

        for x, y in zip(ruta_x, ruta_y):

            if self.holgura_a_obstaculos(rectangulos, x, y) >= holgura:
                punto = (x, y)
            else:
                ancla = (nueva_x[-1], nueva_y[-1]) if nueva_x else (x, y)
                punto = self.puesto_libre(rectangulos, x, y, ancla[0], ancla[1], [], holgura)
                if punto is None:
                    punto = (x, y)

            nueva_x.append(punto[0])
            nueva_y.append(punto[1])

        return nueva_x, nueva_y

    def hueco_de_aproximacion(self, m, x_plan, y_plan, type_formation, signal_formation):

        """"
        Slot the incorporated agent drives straight to while it is still far from it.

        The slot is the mean of the targets its neighbours ahead impose, with the
        same offsets as the formation controller. Beyond DISTANCIA_APROXIMACION_M the
        agent is sent to it directly; closer, the formation controller takes over.

        Arguments:

            m                (Integer)    : physical index of the robot
            x_plan, y_plan   (Float list) : positions used for the formation step
            type_formation   (String)     : active formation
            signal_formation (Tuple)      : formation signs

        Return:

            (Float, Float) = the slot, or None when the formation controller decides
        """""

        if (not AGENTE_LIBRE or NOMBRES_ROBOTS[m] != AGENTE_LIBRE
                or self.t_incorporacion is None or self.incorporacion_en_tolerancia):
            return None

        offsets_x, offsets_y = MetricasFormacion.offsets_formacion(
            type_formation, len(self.miembros), signal_formation)

        huecos = objetivos_de_formacion(
            [x_plan[i] for i in self.miembros], [y_plan[i] for i in self.miembros],
            self.miembros.index(m), offsets_x, offsets_y, radio=RADIO_ENJAMBRE_M)

        if not huecos:
            return None

        x_hueco = sum(h[0] for h in huecos) / len(huecos)
        y_hueco = sum(h[1] for h in huecos) / len(huecos)

        if math.hypot(x_hueco - x_plan[m], y_hueco - y_plan[m]) <= DISTANCIA_APROXIMACION_M:
            return None

        return x_hueco, y_hueco

    def planificar_agente_libre(self, path_leader, AU_path_planning, select_function, select_scene,
                                square_value_x, square_value_y):

        """"
        Route of the free agent along the trail of the swarm.

        A leg planned to the first waypoint of the leader route, where the swarm
        starts the stage, followed by the leader route itself, so the agent comes up
        behind the tail and keeps following it. It joins as soon as a member is
        within the swarm radius, normally during the first leg. The leg ends at the
        start of the route and not further along it because the planner is local:
        from the lower corridor of scenario_test_factory_1, a goal one third along
        the route left the leg 3.09 m short, stuck against the block above it.
        Planned with the same planner and settings as the regrouping routes.

        Arguments:

            path_leader              (List)   : [x list, y list] of the leader route
            AU_path_planning         (String) : algorithm of the path planner
            select_function          (String) : fitness function of the planner
            select_scene             (String) : scenario key of Scenery.py
            square_value_x, square_value_y (List) : objects of the scenario

        Return:

            (List) = [x list, y list] of the route
        """""

        indice = NOMBRES_ROBOTS.index(AGENTE_LIBRE)
        rectangulos = self.rectangulos_de_la_escena(select_scene)

        clientID, robots = self.connect_EVA()
        x_medido, y_medido = EVA_Class_bioinspired.EVA_robot().Position_Robots(clientID, robots)

        x_salida, y_salida = x_medido[indice], y_medido[indice]
        holgura_actual = self.holgura_a_obstaculos(rectangulos, x_salida, y_salida)

        if holgura_actual < HOLGURA_ARRANQUE_PP_M:

            salida = self.puesto_libre(
                rectangulos, x_salida, y_salida, x_salida, y_salida, [],
                HOLGURA_ARRANQUE_PP_M, holgura_segmento=0.9 * min(RADIO_ROBOT_M, holgura_actual))

            if salida is not None:
                x_salida, y_salida = salida

        meta = (path_leader[0][0], path_leader[1][0])

        paso_pp = Histogram_Neighbor.PASO_MAX_PP_SEGUIDOR_M

        ruta_x, ruta_y, _x_bio, _y_bio = Histogram_Neighbor.Histograma_Neighbor().best_neighbor(
            [x_salida], [y_salida], [[meta[0]]], [[meta[1]]],
            square_value_x, square_value_y, 0, AU_path_planning,
            paso_pp, -paso_pp, select_function, select_scene, max_janela=24)

        falta = math.hypot(ruta_x[-1] - meta[0], ruta_y[-1] - meta[1])

        if falta > EVA_Class_bioinspired.RADIO_LLEGADA_M:

            print(f"WARNING: the route of the free agent {AGENTE_LIBRE} ends {falta:.2f} m "
                  f"from the start of the leader route", flush=True)

            Registro_Corrida.evento("agente_libre_ruta_incompleta", robot=AGENTE_LIBRE,
                                    falta_m=round(falta, 3))

        ### Then the trail of the swarm: the leader route from its second waypoint on ###

        ruta = [list(ruta_x) + list(path_leader[0][1:]), list(ruta_y) + list(path_leader[1][1:])]

        ### Clear of the scene objects by the reach of the avoidance (HOLGURA_RUTA_AGENTE_LIBRE_M) ###

        ruta = list(self.ruta_con_holgura(rectangulos, ruta[0], ruta[1], HOLGURA_RUTA_AGENTE_LIBRE_M))

        print(f"[incorporation] {AGENTE_LIBRE} from ({x_medido[indice]:.2f}, {y_medido[indice]:.2f}) "
              f"towards ({meta[0]:.2f}, {meta[1]:.2f}), route of {len(ruta[0])} points", flush=True)

        Registro_Corrida.evento("agente_libre_ruta", robot=AGENTE_LIBRE,
                                desde=[round(x_medido[indice], 3), round(y_medido[indice], 3)],
                                hacia=[round(meta[0], 3), round(meta[1], 3)], puntos=len(ruta[0]))

        return ruta

    def Reagrupar_enjambre(self, path_leader, type_formation_base_data, AU_swarm,
                           AU_path_planning, select_function, select_scene,
                           square_value_x, square_value_y, signal_formation,
                           etapa=None, total_etapas=None):

        """"
        Brings the followers back around the leader before the formation phase.

        See REAGRUPAR_ANTES_DE_FORMACION for why. The positions are read from the
        simulator rather than taken from the routes of the inspection: a robot can
        end an inspection half a metre away from the point it was sent to.

        Arguments:

            as planificar_reagrupamiento, plus
            etapa, total_etapas (Integer, optional) : only used for the progress log

        Return:

            none

        """""

        clientID, robots = self.connect_EVA()

        x_medido, y_medido = EVA_Class_bioinspired.EVA_robot().Position_Robots(
            clientID, robots)

        movimientos, _formacion = self.planificar_reagrupamiento(
            path_leader, x_medido, y_medido, type_formation_base_data, AU_swarm,
            AU_path_planning, select_function, select_scene, square_value_x,
            square_value_y, signal_formation)

        ### One follower at a time, the rest holding still (see planificar_reagrupamiento) ###

        for rutas_x, rutas_y in movimientos:
            self.Simulation_EVA(rutas_x, rutas_y, etapa=etapa, total_etapas=total_etapas,
                                etiqueta="reagrupamiento", Scene=select_scene)

    def rectangulos_de_la_escena(self, Scene):

        """"
        Obstacle rectangles of a scenario, read once and then kept.

        The same list the path planner and the training set are built from, so
        the selector cannot be looking at a different floor from the one the
        robots drive on. Reading it costs a call into Scenery.py, which is why it
        is cached: the control loop asks for it every step.

        Arguments:

            Scene (String) : scenario key of Scenery.py

        Return:

            (List Tuple) = obstacles as (x0, x1, y0, y1)

        """""

        if not hasattr(self, "rectangulos_por_escena"):
            self.rectangulos_por_escena = {}

        if Scene not in self.rectangulos_por_escena:
            self.rectangulos_por_escena[Scene] = \
                Espacio_Libre.rectangulos_de_escena(Scene)

        return self.rectangulos_por_escena[Scene]

    def Formation_controller(self, Particles, Scene, x_swarm, y_swarm):

        """"
        Formation the selector proposes for the space around the swarm.

        What this replaces
        ------------------
        The three descriptors used to come from two hand-written tables per
        scenario: a chain of coordinate tests that turned the position into a
        zone index, and a list that gave that index an area, an x span and a y
        span typed in by hand. That had three consequences. The numbers did not
        agree with the ones the network had been trained on, so the network was
        deployed on inputs it had never seen. The divisor used to normalise them
        did not agree either. And a scenario with no entry in the tables could
        not be run at all, which is why testing on an unseen layout still needed
        a person to look at it and write three numbers.

        They are now measured from the scenario geometry by the same code that
        built the training set, so training and execution share one definition by
        construction. It costs about 0.4 ms per call, negligible against a
        control step.

        Arguments:

            Particles       (Float list) : the 17 weights and biases
            Scene           (String)     : scenario key of Scenery.py
            x_swarm, y_swarm(Float)      : where the swarm is, in metres

        Return:

            output_NN (Integer) = index into type_formation_base_data,
                                  0 = n-gon, 1 = Line_x, 2 = Line_y

        """""

        ### Ablation: the selector is not asked (see FORMACION_FIJA) ###

        if FORMACION_FIJA:
            return INDICE_FORMACION[FORMACION_FIJA]

        rectangulos = self.rectangulos_de_la_escena(Scene)

        entrada_area, entrada_x, entrada_y = Espacio_Libre.descriptores(
            x_swarm, y_swarm, rectangulos)

        ### A position that reads as occupied gives spans of zero, which is not a
        ### description of anything. It happens transiently when the swarm brushes
        ### an obstacle, so the last valid reading is reused rather than feeding
        ### the network three zeros and letting it answer whatever that maps to.

        if not hasattr(self, "ultimos_descriptores"):
            self.ultimos_descriptores = None

        if entrada_x <= 0.0 or entrada_y <= 0.0:

            if self.ultimos_descriptores is None:
                return 0

            entrada_area, entrada_x, entrada_y = self.ultimos_descriptores

        else:
            self.ultimos_descriptores = (entrada_area, entrada_x, entrada_y)

        return self.red_selector(Particles, entrada_area, entrada_x, entrada_y)

    def formacion_en_punto(self, Particles, Scene, x, y):

        """"
        Formation the selector answers at one place, with no memory.

        Formation_controller keeps the last valid reading for the leader's
        anticipated point. Asking about several places through it would mix
        their readings, so the exit check comes here instead.

        Arguments:

            Particles (Float list) : the 17 weights and biases
            Scene     (String)     : scenario key of Scenery.py
            x, y      (Float)      : place to ask about, in metres

        Return:

            (Integer) = index into type_formation_base_data, or None where the
                        place is occupied and says nothing about the space

        """""

        ### Ablation: the selector is not asked (see FORMACION_FIJA) ###

        if FORMACION_FIJA:
            return INDICE_FORMACION[FORMACION_FIJA]

        rectangulos = self.rectangulos_de_la_escena(Scene)

        area, vano_x, vano_y = Espacio_Libre.descriptores(x, y, rectangulos)

        if vano_x <= 0.0 or vano_y <= 0.0:
            return None

        return self.red_selector(Particles, area, vano_x, vano_y)

    def indice_en_ruta(self, path_leader, x, y, hasta):

        """"
        Waypoint of the leader's route closest to a robot, looking back only.

        Only the VENTANA_COLA_PUNTOS waypoints up to 'hasta' are searched, so a
        route that passes the same place twice cannot put a robot on the earlier
        pass.

        Arguments:

            path_leader (List)    : [x list, y list] of the leader's route
            x, y        (Float)   : measured position of the robot
            hasta       (Integer) : last waypoint to consider

        Return:

            (Integer) = waypoint index

        """""

        desde = max(0, hasta - VENTANA_COLA_PUNTOS)

        return min(range(desde, hasta + 1),
                   key=lambda j: (path_leader[0][j] - x) ** 2 + (path_leader[1][j] - y) ** 2)

    def bloqueo_para_relajar(self, Particles, Scene, path_leader, k, indice_decision,
                             x_robots, y_robots, nombres=None):

        """"
        First place along the swarm where n-gone still does not fit.

        Looks from the back of the swarm forward: every robot at its measured
        position, ordered by where it is along the leader's route, then every
        waypoint from the last robot up to the anticipated point. Occupied places
        are skipped, since they say nothing about the space.

        Arguments:

            Particles          (Float list) : the 17 weights and biases
            Scene              (String)     : scenario key of Scenery.py
            path_leader        (List)       : [x list, y list] of the leader's route
            k                  (Integer)    : current waypoint
            indice_decision    (Integer)    : anticipated waypoint the selector used
            x_robots, y_robots (Float list) : measured positions, leader last

        Return:

            (Tuple) = (place, x, y, formation index) of the first place that rules
                      n-gone out, or None when the whole swarm is clear

        """""

        indices = [self.indice_en_ruta(path_leader, x_robots[i], y_robots[i], k)
                   for i in range(len(x_robots))]

        lugares = []

        for i in sorted(range(len(x_robots)), key=lambda i: indices[i]):

            if nombres is not None:
                nombre = nombres[i]
            else:
                nombre = NOMBRES_ROBOTS[i] if i < len(NOMBRES_ROBOTS) else "robot %d" % i

            lugares.append((nombre, x_robots[i], y_robots[i]))

        for j in range(min(indices), indice_decision + 1):
            lugares.append(("route point %d" % (j + 1),
                            path_leader[0][j], path_leader[1][j]))

        for nombre, x, y in lugares:

            formacion = self.formacion_en_punto(Particles, Scene, x, y)

            if formacion is not None and formacion != 0:
                return nombre, x, y, formacion

        return None

    def red_selector(self, Particles, entrada_area, entrada_x, entrada_y):

        """"
        The trained network, from raw descriptors to a formation index.

        Arguments:

            Particles    (Float list) : the 17 weights and biases
            entrada_area (Float)      : free area, m2
            entrada_x    (Float)      : free span along x, m
            entrada_y    (Float)      : free span along y, m

        Return:

            output_NN (Integer) = index into type_formation_base_data

        """""

        if SELECTOR_SOFTMAX:

            ### Same divisors as Datos_Selector.py: the arena, not the sample
            ### maximum, so nothing about the test sets leaks into the scaling.

            entrada_area = entrada_area / NORMALIZACION_ENTRADAS[0]
            entrada_x = entrada_x / NORMALIZACION_ENTRADAS[1]
            entrada_y = entrada_y / NORMALIZACION_ENTRADAS[2]

        ### Hidden layer (2 neurons) ###

        H1 = self.Sigmoid(
            Particles[0] * entrada_area + Particles[1] * entrada_x + Particles[2] * entrada_y + Particles[3])
        H2 = self.Sigmoid(
            Particles[4] * entrada_area + Particles[5] * entrada_x + Particles[6] * entrada_y + Particles[7])

        ### Output layer (3 neurons, one per candidate formation) ###

        logit_1 = Particles[8] * H1 + Particles[9] * H2 + Particles[10]    # n-gon
        logit_2 = Particles[11] * H1 + Particles[12] * H2 + Particles[13]  # Line_x
        logit_3 = Particles[14] * H1 + Particles[15] * H2 + Particles[16]  # Line_y

        if SELECTOR_SOFTMAX:

            ### Softmax (numerically stable) followed by argmax. The index it       ###
            ### returns maps one-to-one onto type_formation_base_data, so the       ###
            ### result is always a valid formation -- no lookup table, no gaps.     ###

            logits = [logit_1, logit_2, logit_3]
            mayor = max(logits)
            exponenciales = [math.exp(v - mayor) for v in logits]
            suma = sum(exponenciales)
            probabilidades = [v / suma for v in exponenciales]

            output_NN = probabilidades.index(max(probabilidades))

            return output_NN

        ### --- Previous deployment scheme, kept for reproducibility --- ###

        NN_1 = self.Sigmoid(logit_1)
        NN_2 = self.Sigmoid(logit_2)
        NN_3 = self.Sigmoid(logit_3)

        R_NN_1 = round(NN_1)
        R_NN_2 = round(NN_2)
        R_NN_3 = round(NN_3)

        if (R_NN_1 == 0) and (R_NN_2 == 0) and (R_NN_3 == 0):
            output_NN = 0

        elif (R_NN_1 == 1) and (R_NN_2 == 0) and (R_NN_3 == 0):
            output_NN = 3

        elif (R_NN_1 == 0) and (R_NN_2 == 1) and (R_NN_3 == 0):
            output_NN = 4

        elif (R_NN_1 == 0) and (R_NN_2 == 0) and (R_NN_3 == 1):
            output_NN = 1

        elif (R_NN_1 == 1) and (R_NN_2 == 1) and (R_NN_3 == 1):
            output_NN = 2
        else:
            output_NN = 0

        return round(output_NN)

    def Sigmoid(self, s):
        """"
        Sigmoid function

        Arguments:

            s   (float) : input function

        Return:

            return  (float) = output function

        """""
        if s >= 10:
            s = 10
        elif s <=-10:
            s=-10

        return 1 / (1 + math.exp(-s))



