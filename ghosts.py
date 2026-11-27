# Copyright (c) 2026 Jaime Alexander Roa
# SPDX-License-Identifier: MIT
# Parte del proyecto "Ghost in the Shell: Cyborg Shell Interface" (ver README.md).
"""
GHOST IN THE SHELL: CYBORG SHELL INTERFACE  (v2)

- Si hay conexión con el SDK de Cortical Labs (`cl`), las neuronas reales
  reciben los estímulos y sus spikes controlan al personaje.
- Si no hay SDK o no hay conexión, se usa un cultivo SIMULADO que recibe los
  mismos estímulos y aprende con una regla de plasticidad sencilla.
- En ambos modos se registran los datos de actividad neuronal en CSV.

Protocolo de estimulación (inspirado en el principio de energía libre / DishBrain):
  * Posición del ghost  -> estímulo codificado por lugar en los canales 8-15.
  * Posición relativa del obstáculo -> canales 16-23 (más ráfagas = más cerca).
  * Golpe -> estímulo NEGATIVO: ruido impredecible, en canales aleatorios y de
    mayor corriente. Mientras esquiva, el estímulo es predecible y ordenado.

Uso:
  python ghosts.py                 # GUI, modo automático (real si hay conexión)
  python ghosts.py --sim           # fuerza la simulación
  python ghosts.py --headless 20000 --sim   # sin ventana, 20000 ticks
En la GUI: tecla F = turbo x10 (solo en simulación).
"""
import argparse
import csv
import json
import os
import random
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np

try:
    import tkinter as tk
except ImportError:  # permite usar --headless sin tkinter
    tk = None

try:
    import cl
    SDK_AVAILABLE = True
except ImportError:
    cl = None
    SDK_AVAILABLE = False


# ==========================================
# CONFIGURACIÓN
# ==========================================
NUM_CHANNELS = 64
# Canales que en la matriz de 64 electrodos suelen no estar disponibles
# (verifica contra la documentación de tu versión del SDK).
UNUSED_CHANNELS = {0, 4, 7, 56, 63}

GHOST_ZONE = list(range(8, 16))      # codifica la posición del ghost
HAZARD_ZONE = list(range(16, 24))    # codifica la posición relativa del obstáculo
SENSORY_CHANNELS = GHOST_ZONE + HAZARD_ZONE
MOTOR_LEFT = [48, 49, 50, 51]
MOTOR_RIGHT = [52, 53, 54, 55]
MOTOR_CHANNELS = MOTOR_LEFT + MOTOR_RIGHT

TICKS_PER_SECOND = 33
STIM_CURRENT_UA = 1.0        # estímulo predecible
AVERSIVE_CURRENT_UA = 2.0    # estímulo negativo (golpe)
MAX_CURRENT_UA = 3.0         # tope de seguridad
STIM_PHASE_US = 160

SHELL_MIN_X, SHELL_MAX_X = 70.0, 530.0


def pos_bin(x):
    """Posición absoluta del ghost -> 0..7"""
    return int(np.clip((x - SHELL_MIN_X) / (SHELL_MAX_X - SHELL_MIN_X) * 8, 0, 7))


def rel_bin(dx):
    """Desplazamiento obstáculo-ghost (-240..240) -> 0..7"""
    return int(np.clip((dx + 240.0) / 480.0 * 8, 0, 7))


# ==========================================
# 1. CULTIVO SIMULADO (con plasticidad)
# ==========================================
class SimulatedCulture:
    """Red sensorial(16) -> motora(8) con trazas de elegibilidad.

    Es un modelo de juguete: no pretende reproducir neuronas reales, solo
    reaccionar a los mismos estímulos y poder aprender de ellos.
    """

    ELIG_DECAY = 0.97
    LR_REWARD = 0.10
    LR_PUNISH = 0.20
    HOMEOSTASIS = 0.0005
    W_MIN, W_MAX = -0.3, 3.0

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.sens_index = {ch: i for i, ch in enumerate(SENSORY_CHANNELS)}
        self.motor_idx = np.array(MOTOR_CHANNELS)
        self.W = self.rng.uniform(0.0, 0.2, (len(SENSORY_CHANNELS), len(MOTOR_CHANNELS)))
        self.W0 = self.W.copy()
        self.elig = np.zeros_like(self.W)
        self.drive_in = np.zeros(len(SENSORY_CHANNELS))
        self.extra = np.zeros(NUM_CHANNELS)
        self.noise = 0.0

    def stimulate(self, channels, kind):
        for ch in channels:
            if 0 <= ch < NUM_CHANNELS:
                self.extra[ch] = 1.0
                if ch in self.sens_index:
                    self.drive_in[self.sens_index[ch]] = 1.0
        if kind == "AVERSIVE":
            self.noise = 1.0

    def step(self):
        n_mot = len(MOTOR_CHANNELS)
        drive = self.drive_in @ self.W
        p_mot = 0.03 + 0.35 * drive + self.noise * self.rng.uniform(0, 0.6, n_mot)
        mot = self.rng.random(n_mot) < np.clip(p_mot, 0.0, 0.95)

        p_bg = 0.02 + 0.6 * self.extra + 0.25 * self.noise
        counts = (self.rng.random(NUM_CHANNELS) < p_bg).astype(int)
        counts[self.motor_idx] = mot.astype(int)
        counts[list(UNUSED_CHANNELS)] = 0

        self.elig = self.ELIG_DECAY * self.elig + np.outer(self.drive_in, mot)
        self.homeostasis()
        self.drive_in[:] = 0.0
        self.extra[:] = 0.0
        self.noise *= 0.6
        return counts

    def _norm_elig(self):
        m = self.elig.max()
        return self.elig / m if m > 1e-9 else self.elig

    def reward(self, strength=1.0):
        self.W = np.clip(self.W + self.LR_REWARD * strength * self._norm_elig(),
                         self.W_MIN, self.W_MAX)

    def punish(self, strength=1.0):
        # Debilita lo que estaba activo y refuerza la alternativa (motoras del lado
        # opuesto), de modo que el castigo también oriente hacia otra conducta.
        e = self._norm_elig()
        n = len(MOTOR_LEFT)
        flipped = np.concatenate([e[:, n:], e[:, :n]], axis=1)
        self.W = np.clip(self.W + self.LR_PUNISH * strength * (flipped - e),
                         self.W_MIN, self.W_MAX)

    def homeostasis(self):
        """Decaimiento lento hacia el peso inicial: evita saturación."""
        self.W += self.HOMEOSTASIS * (self.W0 - self.W)


# ==========================================
# 2. INTERFAZ NEURONAL (REAL o SIMULADA)
# ==========================================
class NeuralInterface:
    """En modo REAL el bucle del SDK corre en un hilo propio, a su ritmo
    (cl exige terminar cada tick a tiempo). El juego solo lee los spikes
    acumulados y encola estímulos; el hilo los aplica en su siguiente tick."""

    WATCHDOG_S = 3.0

    def __init__(self, force_sim=False, seed=None):
        self.mode = "SIM"
        self.note = ""
        self.sim = SimulatedCulture(seed)
        self.stim_errors = 0
        self._ctx = None
        self.neurons = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._acc = np.zeros(NUM_CHANNELS, dtype=int)
        self._pending = []
        self._failed = None
        self._last_tick_time = 0.0
        self.real_ticks = 0

        if force_sim:
            self.note = "Simulación forzada (--sim)."
        elif not SDK_AVAILABLE:
            self.note = "Módulo 'cl' no encontrado: simulación local."
        else:
            self._try_connect()
        print(f"[INFO] Modo: {self.mode}. {self.note}")

    # ---------- conexión ----------
    def _try_connect(self):
        try:
            self._ctx = cl.open()
            self.neurons = self._ctx.__enter__()
            self._last_tick_time = time.time()
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
            self.mode = "REAL"
            self.note = "Conectado al SDK de Cortical Labs."
        except Exception as e:
            self._release_real()
            self.mode = "SIM"
            self.note = f"No se pudo conectar ({type(e).__name__}: {e}); usando simulación."

    def _worker(self):
        """Bucle del SDK: lee spikes y aplica los estímulos encolados."""
        empty_runs = 0
        while not self._stop.is_set():
            ticks_in_run = 0
            try:
                for tick in self.neurons.loop(ticks_per_second=TICKS_PER_SECOND, ignore_jitter=True):
                    ticks_in_run += 1
                    counts = np.zeros(NUM_CHANNELS, dtype=int)
                    for s in tick.analysis.spikes:
                        ch = int(s.channel)
                        if 0 <= ch < NUM_CHANNELS:
                            counts[ch] += 1
                    with self._lock:
                        self._acc += counts
                        pending, self._pending = self._pending, []
                        self.real_ticks += 1
                        self._last_tick_time = time.time()
                    for ev in pending:
                        self._stim_real(ev)
                    if self._stop.is_set():
                        return
            except Exception as e:
                self._failed = f"{type(e).__name__}: {e}"
                return
            # el bucle terminó solo (sin excepción): reiniciarlo, salvo que no avance
            empty_runs = empty_runs + 1 if ticks_in_run == 0 else 0
            if empty_runs >= 3:
                self._failed = "el bucle del SDK no produce ticks"
                return
            time.sleep(0.01)

    def _release_real(self):
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._thread = None
        if self._ctx is not None:
            try:
                self._ctx.__exit__(None, None, None)
            except Exception:
                pass
        self._ctx = self.neurons = None

    def _fallback_to_sim(self, reason):
        print(f"[AVISO] Se pierde la lectura real ({reason}). Cambio a simulación.")
        self._release_real()
        self.mode = "SIM"
        self.note = f"Respaldo a simulación: {reason}"

    # ---------- estímulos ----------
    def stimulate(self, events):
        """events: lista de dicts {kind, channels, current, burst}"""
        for ev in events:
            ev["current"] = float(min(abs(ev["current"]), MAX_CURRENT_UA))
        if self.mode == "REAL":
            with self._lock:
                self._pending.extend(events)
                del self._pending[:-60]      # no acumular sin límite
        else:
            for ev in events:
                self.sim.stimulate(ev["channels"], ev["kind"])

    def _stim_real(self, ev):
        chans = [c for c in ev["channels"] if 0 <= c < NUM_CHANNELS and c not in UNUSED_CHANNELS]
        if not chans:
            return
        try:
            design = cl.StimDesign(STIM_PHASE_US, -ev["current"], STIM_PHASE_US, ev["current"])
            channel_set = cl.ChannelSet(*chans)
            if ev.get("burst", 1) > 1:
                self.neurons.stim(channel_set, design, cl.BurstDesign(ev["burst"], 100))
            else:
                self.neurons.stim(channel_set, design)
        except Exception as e:
            self.stim_errors += 1
            if self.stim_errors <= 3:
                print(f"[ERROR] stim falló ({type(e).__name__}: {e}).")

    # ---------- lectura ----------
    def fetch_spikes(self):
        if self.mode == "REAL":
            if self._failed:
                self._fallback_to_sim(self._failed)
            elif time.time() - self._last_tick_time > self.WATCHDOG_S:
                self._fallback_to_sim(f"sin datos del SDK durante {self.WATCHDOG_S:.0f} s")
            else:
                with self._lock:
                    counts, self._acc = self._acc, np.zeros(NUM_CHANNELS, dtype=int)
                return counts
        return self.sim.step()

    def close(self):
        self._release_real()
        print("[INFO] Interfaz neuronal cerrada.")


# ==========================================
# 3. ENTORNO DEL JUEGO
# ==========================================
class CyberShellGame:
    def __init__(self):
        self.shell_x = 300.0
        self.hazard_x = float(random.randint(120, 480))
        self.hazard_y = -50.0
        self.score = 0
        self.is_hit = False
        self.hazard_reset = False

    def update(self, action):
        if action == "LEFT":
            self.shell_x -= 12.0
        elif action == "RIGHT":
            self.shell_x += 12.0
        self.shell_x = max(SHELL_MIN_X, min(SHELL_MAX_X, self.shell_x))

        self.hazard_reset = False
        self.hazard_y += 8
        if self.hazard_y > 550:
            self.hazard_y = 0
            self.hazard_x = float(random.randint(120, 480))
            self.score += 10
            self.hazard_reset = True

        self.is_hit = (abs(self.shell_x - self.hazard_x) < 45) and (370 < self.hazard_y < 440)
        return self.is_hit


# ==========================================
# 4. REGISTRO DE DATOS
# ==========================================
class DataLogger:
    def __init__(self, base_dir=None):
        base = base_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "registros")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(base, f"sesion_{stamp}")
        os.makedirs(self.dir, exist_ok=True)

        self.f_act = open(os.path.join(self.dir, "actividad.csv"), "w", newline="", encoding="utf-8")
        self.w_act = csv.writer(self.f_act)
        self.w_act.writerow(
            ["tick", "t_s", "fuente", "accion", "ghost_x", "obstaculo_x", "obstaculo_y",
             "golpe", "puntuacion", "episodio", "estimulo_enviado", "n_canales_estim",
             "corriente_max_uA", "act_izq", "act_der", "spikes_total"]
            + [f"ch{c:02d}" for c in range(NUM_CHANNELS)]
        )
        self.f_ep = open(os.path.join(self.dir, "episodios.csv"), "w", newline="", encoding="utf-8")
        self.w_ep = csv.writer(self.f_ep)
        self.w_ep.writerow(["episodio", "tick", "fuente", "esquivado", "ticks_golpe", "puntuacion"])
        self.t0 = time.time()
        self._n = 0

    def log_tick(self, row):
        self.w_act.writerow(row)
        self._n += 1
        if self._n % 200 == 0:
            self.f_act.flush()
            self.f_ep.flush()

    def log_episode(self, row):
        self.w_ep.writerow(row)

    def write_summary(self, summary):
        with open(os.path.join(self.dir, "resumen.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    def close(self):
        self.f_act.close()
        self.f_ep.close()


# ==========================================
# 5. CONTROLADOR (un tick completo del sistema)
# ==========================================
class Controller:
    def __init__(self, force_sim=False, seed=None, learning=True):
        self.neural = NeuralInterface(force_sim, seed)
        self.game = CyberShellGame()
        self.logger = DataLogger()
        self.learning = learning
        self.usable = [c for c in range(NUM_CHANNELS) if c not in UNUSED_CHANNELS]

        self.tick = 0
        self.episode = 0
        self.episode_hit = False
        self.episode_hit_ticks = 0
        self.rewarded = False
        self.prev_hit = False

        self.results = []                 # 1 = esquivó, 0 = golpe
        self.recent = deque(maxlen=20)
        self.curve = []                   # tasa de esquive móvil (20 episodios)
        self.source_ticks = {"REAL": 0, "SIM": 0}
        self.total_spikes = 0

        self.last_counts = np.zeros(NUM_CHANNELS, dtype=int)
        self.last_action = "HOLD"
        self.last_stim_channels = []
        self.last_stim_kind = "NONE"
        print(f"[INFO] Registros en: {self.logger.dir}")

    # ---- estímulos según el estado del juego ----
    def build_stimuli(self):
        g = self.game
        if g.is_hit:
            # Estímulo NEGATIVO: ruido impredecible, canales y ráfagas aleatorios
            chans = random.sample(self.usable, random.randint(12, 24))
            return [{"kind": "AVERSIVE", "channels": chans,
                     "current": AVERSIVE_CURRENT_UA, "burst": random.randint(1, 3)}]
        events = [{"kind": "GHOST", "channels": [GHOST_ZONE[pos_bin(g.shell_x)]],
                   "current": STIM_CURRENT_UA, "burst": 1}]
        if g.hazard_y > 150:
            prox = min(1.0, g.hazard_y / 440.0)
            events.append({"kind": "HAZARD",
                           "channels": [HAZARD_ZONE[rel_bin(g.hazard_x - g.shell_x)]],
                           "current": STIM_CURRENT_UA, "burst": 1 + int(prox * 2)})
        return events

    def step(self):
        g = self.game
        counts = self.neural.fetch_spikes()
        l_act = int(sum(counts[c] for c in MOTOR_LEFT))
        r_act = int(sum(counts[c] for c in MOTOR_RIGHT))

        action = "HOLD"
        if l_act > r_act and l_act >= 1:
            action = "LEFT"
        elif r_act > l_act and r_act >= 1:
            action = "RIGHT"

        collision = g.update(action)
        sim = self.neural.sim if self.neural.mode == "SIM" else None

        # ---- aprendizaje (solo el cultivo simulado tiene pesos que modificar) ----
        if collision:
            self.episode_hit = True
            self.episode_hit_ticks += 1
            if sim and self.learning:
                sim.punish()
        elif self.prev_hit and sim and self.learning:
            sim.reward(0.5)   # logró salir de la zona de golpe
        if (not self.episode_hit and not self.rewarded and g.hazard_y > 440):
            self.rewarded = True
            if sim and self.learning:
                sim.reward(1.0)  # esquivó el obstáculo completo
        self.prev_hit = collision

        # ---- fin de episodio ----
        if g.hazard_reset:
            self.episode += 1
            dodged = 0 if self.episode_hit else 1
            self.results.append(dodged)
            self.recent.append(dodged)
            if len(self.results) >= 5:
                self.curve.append(float(np.mean(self.recent)))
            self.logger.log_episode([self.episode, self.tick, self.neural.mode, dodged,
                                     self.episode_hit_ticks, g.score])
            self.episode_hit = False
            self.episode_hit_ticks = 0
            self.rewarded = False

        # ---- estimular según el nuevo estado ----
        events = self.build_stimuli()
        self.neural.stimulate(events)
        stim_channels = sorted({c for ev in events for c in ev["channels"]})
        kinds = "+".join(ev["kind"] for ev in events)

        # ---- registro ----
        total = int(counts.sum())
        self.total_spikes += total
        self.source_ticks[self.neural.mode] += 1
        self.logger.log_tick(
            [self.tick, round(time.time() - self.logger.t0, 3), self.neural.mode, action,
             round(g.shell_x, 1), round(g.hazard_x, 1), g.hazard_y, int(collision), g.score,
             self.episode, kinds, len(stim_channels), max(ev["current"] for ev in events),
             l_act, r_act, total] + [int(x) for x in counts]
        )

        self.tick += 1
        self.last_counts = counts
        self.last_action = action
        self.last_stim_channels = stim_channels
        self.last_stim_kind = kinds
        return collision

    # ---- resumen ----
    def summary(self):
        res = self.results
        blocks = [round(float(np.mean(res[i:i + 20])), 3) for i in range(0, len(res) - 19, 20)]
        q = max(1, len(res) // 5)
        return {
            "ticks": self.tick,
            "episodios": len(res),
            "esquives": int(sum(res)),
            "golpes": int(len(res) - sum(res)),
            "tasa_esquive_primer_20pct": round(float(np.mean(res[:q])), 3) if res else None,
            "tasa_esquive_ultimo_20pct": round(float(np.mean(res[-q:])), 3) if res else None,
            "tasa_esquive_por_bloques_de_20": blocks,
            "spikes_por_tick_medio": round(self.total_spikes / max(1, self.tick), 3),
            "ticks_por_fuente": self.source_ticks,
            "errores_estimulo": self.neural.stim_errors,
            "nota_conexion": self.neural.note,
            "aprendizaje_activado": self.learning,
        }

    def close(self):
        summary = self.summary()
        self.logger.write_summary(summary)
        self.logger.close()
        self.neural.close()
        print("[INFO] Resumen:", json.dumps(summary, ensure_ascii=False))


# ==========================================
# 6. INTERFAZ GRÁFICA
# ==========================================
class CyberApp:
    def __init__(self, root, controller):
        self.root = root
        self.c = controller
        self.fast = False
        root.title("GHOST IN THE SHELL: CYBORG SHELL INTERFACE")
        root.geometry("900x600")
        root.configure(bg="#0a0e17")
        self.canvas = tk.Canvas(root, width=900, height=600, bg="#0a0e17", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        root.bind("<f>", self.toggle_fast)
        root.bind("<F>", self.toggle_fast)

        self.trail_positions = []
        self.max_trail = 5
        self.particles = [{"x": random.randint(100, 500), "y": random.randint(20, 580),
                           "speed": random.randint(2, 6),
                           "char": random.choice(["0", "1", "•", "+", "x"])} for _ in range(20)]
        self.run_loop()

    def toggle_fast(self, _event=None):
        self.fast = not self.fast

    def run_loop(self):
        steps = 10 if (self.fast and self.c.neural.mode == "SIM") else 1
        collision = False
        for _ in range(steps):
            collision = self.c.step() or collision
        self.trail_positions.append((self.c.game.shell_x, collision))
        if len(self.trail_positions) > self.max_trail:
            self.trail_positions.pop(0)
        for p in self.particles:
            p["y"] += p["speed"]
            if p["y"] > 580:
                p["y"] = 20
                p["x"] = random.randint(100, 500)
        self.draw(collision)
        self.root.after(30, self.run_loop)

    def draw(self, collision):
        c, g, cv = self.c, self.c.game, self.canvas
        cv.delete("all")
        cv.create_rectangle(20, 20, 580, 580, fill="#0f1624", outline="#00a0ff", width=2)
        cv.create_rectangle(610, 20, 880, 580, fill="#0f1624", outline="#00ffb4", width=2)
        cv.create_line(100, 20, 100, 580, fill="#1e2d46", width=2)
        cv.create_line(500, 20, 500, 580, fill="#1e2d46", width=2)

        for p in self.particles:
            cv.create_text(p["x"], p["y"], text=p["char"],
                           fill="#5a1e3c" if collision else "#1e3c5a", font=("Courier", 10))

        cv.create_rectangle(g.hazard_x - 40, g.hazard_y, g.hazard_x + 40, g.hazard_y + 22,
                            fill="#ff0055" if collision else "#b43264", outline="")

        for tx, t_hit in self.trail_positions[:-1]:
            t_color = "#4d1929" if t_hit else "#194d3c"
            cv.create_oval(tx - 6, 390, tx + 6, 400, fill=t_color, outline="")
            cv.create_rectangle(tx - 8, 410, tx + 8, 430, fill=t_color, outline="")

        sx = g.shell_x
        sh = "#ff0055" if collision else "#00ffb4"
        ac = "#c8dcf0"
        cv.create_oval(sx - 9, 385, sx + 9, 403, fill=sh, outline=ac, width=1)
        cv.create_line(sx - 6, 393, sx + 6, 393, fill="#ffffff", width=2)
        cv.create_rectangle(sx - 12, 405, sx + 12, 432, fill=sh, outline=ac, width=1)
        cv.create_oval(sx - 3, 415, sx + 3, 421, fill="#ffffff", outline="")
        cv.create_line(sx - 12, 408, sx - 20, 428, fill=sh, width=3)
        cv.create_line(sx + 12, 408, sx + 20, 428, fill=sh, width=3)
        cv.create_line(sx - 6, 432, sx - 10, 455, fill=sh, width=3)
        cv.create_line(sx + 6, 432, sx + 10, 455, fill=sh, width=3)

        # ---- panel de estado ----
        real = c.neural.mode == "REAL"
        cv.create_text(630, 35, anchor="nw", text="CYBORG SHELL [CL-SDK]", fill="#00ffb4",
                       font=("Courier", 13, "bold"))
        cv.create_text(630, 58, anchor="nw",
                       text="SDK CL (hardware o simulador)" if real else "SIMULACIÓN LOCAL",
                       fill="#00ffb4" if real else "#ffc800", font=("Courier", 10, "bold"))
        n_ep = len(c.results)
        rate = f"{100 * np.mean(c.recent):.0f}%" if c.recent else "--"
        lines = [
            f"Acción Ghost: {c.last_action}",
            f"Puntuación: {g.score}",
            f"Colisión EMP: {'SÍ' if collision else 'NO'}",
            f"Episodios: {n_ep}  Esquive: {rate}",
            f"Estímulo: {c.last_stim_kind}" + (" x10" if self.fast else ""),
        ]
        for i, text in enumerate(lines):
            color = "#ff0055" if (i == 2 and collision) else "#c8dcf0"
            cv.create_text(630, 80 + i * 18, anchor="nw", text=text, fill=color, font=("Courier", 10))

        # ---- matriz de electrodos: spikes (relleno) y canales estimulados (borde) ----
        cell, gx, gy = 22, 630, 180
        stim = set(c.last_stim_channels)
        aversive = c.last_stim_kind == "AVERSIVE"
        for row in range(8):
            for col in range(8):
                idx = row * 8 + col
                spike = c.last_counts[idx] > 0
                fill = "#ff0055" if (spike and collision) else ("#00ffb4" if spike else "#1e283c")
                x1, y1 = gx + col * (cell + 4), gy + row * (cell + 4)
                if idx in stim:
                    cv.create_rectangle(x1 - 2, y1 - 2, x1 + cell + 2, y1 + cell + 2,
                                        outline="#ff0055" if aversive else "#00a0ff", width=2)
                cv.create_rectangle(x1, y1, x1 + cell, y1 + cell, fill=fill, outline="")
        cv.create_text(630, gy + 8 * 26 + 2, anchor="nw",
                       text="relleno=spike  borde=estímulo", fill="#5a7090", font=("Courier", 8))

        # ---- curva de aprendizaje ----
        x0, y0, x1c, y1c = 630, 420, 865, 545
        cv.create_text(x0, y0 - 16, anchor="nw", text="Tasa de esquive (últimos 20)",
                       fill="#c8dcf0", font=("Courier", 9))
        cv.create_rectangle(x0, y0, x1c, y1c, outline="#1e2d46")
        cv.create_text(x0 + 2, y0 + 1, anchor="nw", text="100%", fill="#5a7090", font=("Courier", 7))
        cv.create_text(x0 + 2, y1c - 11, anchor="nw", text="0%", fill="#5a7090", font=("Courier", 7))
        pts = c.curve[-120:]
        if len(pts) >= 2:
            coords = []
            for i, v in enumerate(pts):
                coords += [x0 + i * (x1c - x0) / (len(pts) - 1), y1c - v * (y1c - y0)]
            cv.create_line(*coords, fill="#00ffb4", width=2)
        cv.create_text(630, 556, anchor="nw", text="F: turbo x10 (sim)", fill="#5a7090",
                       font=("Courier", 8))

    def on_closing(self):
        self.c.close()
        self.root.destroy()


# ==========================================
# 7. PUNTO DE ENTRADA
# ==========================================
def run_headless(ticks, force_sim, seed, learning=True):
    c = Controller(force_sim=force_sim, seed=seed, learning=learning)
    try:
        for _ in range(ticks):
            c.step()
    finally:
        c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="forzar simulación local")
    ap.add_argument("--headless", type=int, default=0, metavar="TICKS", help="ejecutar sin ventana")
    ap.add_argument("--no-learning", action="store_true", help="desactivar plasticidad simulada")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    if args.headless:
        run_headless(args.headless, args.sim, args.seed, not args.no_learning)
        return

    if tk is None:
        raise SystemExit("tkinter no está disponible; usa --headless.")
    root = tk.Tk()
    controller = Controller(force_sim=args.sim, seed=args.seed, learning=not args.no_learning)
    app = CyberApp(root, controller)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
