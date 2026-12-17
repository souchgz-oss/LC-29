import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    # [LLM] Código generado con Claude (Anthropic, Claude Opus 5.5) — ver nota sobre LLM.
    import json
    import random
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap
    from z3 import (And, BoolVal, Bool, If, Not, Or, PbEq, PbGe, PbLe, Solver,
                    Sum, Xor, is_true, sat, simplify, substitute, unknown, unsat)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TP2 · Ejercicio 1 — *Game of Life* como máquina de estados finita

    **Lógica Computacional 2026-2027** · Grupo G29

    > **Uso de LLM.** Todo el código Python de este notebook fue generado por
    > **Claude (Anthropic, modelo Claude Opus 5.5)** a partir de las decisiones de
    > modelado tomadas por el grupo (descritas en la sección 2) y fue probado por el
    > grupo. Las celdas generadas están marcadas con el comentario `# [LLM]`.
    > Diálogo completo con el LLM: **https://claude.ai/share/2574b2b5-2c0f-4242-b58d-9ac5c91f72c3**.

    ## 1. El problema

    Se modifica el autómata celular de Conway para que tenga un espacio de estados finito:

    * Una rejilla de $N\times N$ células **normales** booleanas $(i,j)\in\{1..N\}^2$, con $N>16$.
    * Al inicio sólo están vivas las células normales con $i,j\le 3$ (un bloque $3\times 3$ en la esquina).
    * Alrededor hay una **frontera** de células constantes: las **iniciales** (algún índice $=0$),
      aleatorias con probabilidad $1/2$, y las **finales** (algún índice $=N+1$, ninguno $=0$), siempre muertas.
    * Las normales siguen la regla **B3/S23**: nace con exactamente 3 vecinos vivos y sobrevive con 2 ó 3.
      Dos células son vecinas sse $\max(|i_0-i_1|,|j_0-j_1|)=1$.
    * Un **estado de error** es aquel en que todas las células normales están muertas.

    Se pide construir la FSM con dos relaciones de transición (síncrona y asíncrona, elegidas por un
    parámetro) y probar o refutar:

    1. nunca se alcanza el estado de error;
    2. ninguna célula normal está permanentemente muerta ni permanentemente viva.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Decisiones de modelado

    **Estado.** Una variable booleana de Z3 por célula normal ($N^2$ variables por estado). Las células
    de la frontera son **constantes de Python** (0/1) y no variables de Z3: así las fórmulas son más pequeñas y
    la frontera es idéntica en todos los estados de la traza.

    **Frontera.** La fila $0$ y la columna $0$ son aleatorias con una semilla fija (`random.Random(seed)`);
    la fila $N+1$ y la columna $N+1$ están muertas.

    *Inconsistencia del enunciado.* Contando con índices $0..N+1$, hay $2N+1$ células con un índice $0$ (y el
    otro en $0..N$) y $2N+1$ con un índice $N+1$ y ninguno $0$; los números $2N+1$ / $2N+3$ del enunciado
    sólo cuadran según dónde se pongan las esquinas $(0,N+1)$ y $(N+1,0)$. Decidimos que **la frontera
    superior/izquierda tiene prioridad**: esas dos esquinas son aleatorias. Resultan $2N+3$ células iniciales y
    $2N+1$ finales. Las esquinas importan porque son vecinas de $(1,N)$ y de $(N,1)$.

    **Transición síncrona.** Todas las células normales se actualizan a la vez según la regla:
    $s'_{ij} = \mathrm{regla}_{ij}(s)$. Con la frontera fija el sistema es **determinista**.

    **Transición asíncrona (opción B).** Llamamos *inestable* a una célula cuyo valor según la regla es
    distinto del actual. En cada paso **exactamente una célula inestable cambia** de valor, elegida de forma no
    determinista. Si no hay células inestables (estado estable), el estado se repite (**auto-lazo**), para que
    toda traza sea infinita. Descartamos la opción "se elige una célula y puede quedar igual" porque
    permitiría trazas que no cambian nunca y refutaría la propiedad (ii) de forma trivial.

    **Interpretación de la propiedad (ii).** *"Permanentemente muerta"* = muerta en **todos los estados
    alcanzables** (análogo para "viva"). Es una pregunta de alcanzabilidad: un testigo (traza en que la
    célula está viva) refuta "siempre muerta", y un invariante inductivo lo prueba. La lectura alternativa
    "muerta a partir de cierto momento" ($\mathsf{FG}$) se comprobaría con lazos, pero con la opción B sería
    trivialmente falsa en cuanto se alcanza un estado estable (el auto-lazo deja todas las células fijas).

    **Herramientas.** BMC para encontrar contraejemplos y testigos, $k$-inducción para probar, un
    **invariante más fuerte** cuando la $k$-inducción falla, y un **simulador NumPy** independiente para
    comprobar que el modelo Z3 es correcto.
    """)
    return


@app.cell
def _():
    # [LLM] Parámetros del modelo (el parámetro MODO selecciona la relación de transición)
    N = 17               # dimensión de la rejilla de células normales
    SEED = 1             # semilla de la frontera usada en las pruebas principales
    SEED_ERR = 197       # semilla en que el modo síncrono sí alcanza el error
    MODO = "sync"        # "sync" (síncrono) | "async" (asíncrono, opción B)
    ENCODING = "pb"      # conteo de vecinos: "pb" (pseudo-booleano) | "arith" (Sum de If)
    TIMEOUT_MS = 120_000 # tiempo máximo por consulta Z3
    return ENCODING, MODO, N, SEED, SEED_ERR, TIMEOUT_MS


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Simulador NumPy (modelo de referencia)

    Implementación directa de las reglas, independiente de Z3. Sirve para (a) comprobar que las trazas
    encontradas por Z3 son ejecuciones reales y (b) calcular la traza síncrona completa, de la que sacamos el
    invariante.
    """)
    return


@app.function
def make_border(N, seed):
    # [LLM]
    """Matriz (N+2)x(N+2) con la frontera: fila 0 y columna 0 aleatorias (semilla
    fija; incluye las esquinas (0,N+1) y (N+1,0)); fila N+1 y columna N+1 muertas.
    Las posiciones de las células normales quedan a 0 y no se usan."""
    rng = random.Random(seed)
    B = np.zeros((N + 2, N + 2), dtype=np.int8)
    for j in range(N + 2):
        B[0, j] = rng.random() < 0.5
    for i in range(1, N + 2):
        B[i, 0] = rng.random() < 0.5
    return B


@app.function
def initial_grid(N):
    # [LLM]
    """Estado inicial: sólo el bloque 3x3 de la esquina (1..3, 1..3) está vivo."""
    G = np.zeros((N, N), dtype=np.int8)
    G[:3, :3] = 1
    return G


@app.function
def neighbours(grid, B):
    # [LLM]
    """Número de vecinos vivos de cada célula normal (incluye la frontera)."""
    N = grid.shape[0]
    P = B.copy()
    P[1:N + 1, 1:N + 1] = grid
    n = np.zeros((N, N), dtype=np.int16)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                n += P[1 + di:N + 1 + di, 1 + dj:N + 1 + dj]
    return n


@app.function
def rule(grid, B):
    # [LLM]
    """Aplica B3/S23 a todas las células normales a la vez."""
    n = neighbours(grid, B)
    return np.where(grid == 1, (n == 2) | (n == 3), n == 3).astype(np.int8)


@app.function
def simulate_sync(N, B, max_steps=1_000_000):
    # [LLM]
    """Simula el modo síncrono hasta repetir un estado.  Devuelve
    (estados, mu, lam): estados[0..mu+lam-1] son todos distintos y el sucesor
    del último es estados[mu]; mu = prefijo, lam = longitud del ciclo."""
    g = initial_grid(N)
    seen, states = {}, []
    while True:
        key = g.tobytes()
        if key in seen:
            mu = seen[key]
            return states, mu, len(states) - mu
        seen[key] = len(states)
        states.append(g)
        g = rule(g, B)
        if len(states) > max_steps:
            raise RuntimeError("no se encontró ciclo")


@app.function
def valid_async_step(g0, g1, B):
    # [LLM]
    """¿Es g0 -> g1 un paso asíncrono válido (opción B)?"""
    R = rule(g0, B)
    diff = np.argwhere(g0 != g1)
    if (R == g0).all():                       # estado estable: auto-lazo
        return len(diff) == 0
    if len(diff) != 1:                        # cambia exactamente una célula
        return False
    i, j = diff[0]
    return bool(R[i, j] != g0[i, j])


@app.function
def valid_trace(trace, B, mode):
    # [LLM]
    """Valida una traza completa con el simulador."""
    if not (trace[0] == initial_grid(trace[0].shape[0])).all():
        return False
    for g0, g1 in zip(trace, trace[1:]):
        ok = (rule(g0, B) == g1).all() if mode == "sync" else valid_async_step(g0, g1, B)
        if not ok:
            return False
    return True


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. La FSM en Z3

    Para cada estado $s$ y célula $(i,j)$, los vecinos se separan en variables normales $V_{ij}$ y una
    constante $c_{ij}$ (vecinos vivos de la frontera). Con $n=|V_{ij}\cap\text{vivas}|$:

    $$\mathrm{regla}_{ij}(s) \;=\; \mathsf{if}\; s_{ij}\;\mathsf{then}\; 2-c_{ij}\le n\le 3-c_{ij}\;\mathsf{else}\; n=3-c_{ij}$$

    El conteo se codifica con restricciones **pseudo-booleanas** (`PbEq`, `PbGe`, `PbLe`) o, como alternativa,
    con aritmética entera (`Sum(If(v,1,0))`); la sección 7 compara ambas.

    * $\mathsf{Init}(s)\equiv \bigwedge_{i,j\le3}s_{ij}\wedge\bigwedge_{\text{resto}}\neg s_{ij}$
    * Síncrona: $\mathsf{T}(s,s')\equiv\bigwedge_{ij} s'_{ij}=\mathrm{regla}_{ij}(s)$
    * Asíncrona: con $\mathit{ch}_{ij}\equiv \mathrm{regla}_{ij}(s)\oplus s_{ij}$ (inestable) y $d_{ij}\equiv s'_{ij}\oplus s_{ij}$ (cambia):
      $$\mathsf{T}(s,s')\equiv\Big(\bigwedge\neg \mathit{ch}_{ij}\wedge\bigwedge\neg d_{ij}\Big)\;\vee\;\Big(\textstyle\sum d_{ij}=1\;\wedge\;\bigwedge (d_{ij}\to \mathit{ch}_{ij})\Big)$$
    * $\mathsf{Error}(s)\equiv\bigwedge_{ij}\neg s_{ij}$
    """)
    return


@app.class_definition
class GameOfLifeFSM:
    # [LLM]
    """FSM del Game of Life finito.  mode: "sync" | "async"; encoding: "pb" | "arith"."""

    def __init__(self, N=17, seed=0, mode="sync", encoding="pb"):
        assert mode in ("sync", "async") and encoding in ("pb", "arith")
        self.N, self.seed, self.mode, self.encoding = N, seed, mode, encoding
        self.B = make_border(N, seed)
        self.cells = [(i, j) for i in range(1, N + 1) for j in range(1, N + 1)]

    # ---------------------------------------------------------------- estado
    def declare(self, k):
        """Variables del estado k (k puede ser un número o un nombre)."""
        return {(i, j): Bool(f"c{k}_{i}_{j}") for (i, j) in self.cells}

    def _nb(self, s, i, j):
        """Vecinos de (i,j): lista de variables normales + nº de vecinos vivos de la frontera."""
        vs, c = [], 0
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                a, b = i + di, j + dj
                if 1 <= a <= self.N and 1 <= b <= self.N:
                    vs.append(s[(a, b)])
                else:
                    c += int(self.B[a, b])
        return vs, c

    def _count_eq(self, vs, k):
        if k < 0 or k > len(vs):
            return BoolVal(False)
        if self.encoding == "pb":
            return PbEq([(v, 1) for v in vs], k)
        return Sum([If(v, 1, 0) for v in vs]) == k

    def _count_in(self, vs, lo, hi):
        lo, hi = max(lo, 0), min(hi, len(vs))
        if lo > hi:
            return BoolVal(False)
        if self.encoding == "pb":
            ps = [(v, 1) for v in vs]
            return And(PbGe(ps, lo), PbLe(ps, hi))
        n = Sum([If(v, 1, 0) for v in vs])
        return And(n >= lo, n <= hi)

    def rule(self, s, i, j):
        vs, c = self._nb(s, i, j)
        return If(s[(i, j)], self._count_in(vs, 2 - c, 3 - c), self._count_eq(vs, 3 - c))

    # ------------------------------------------------------- componentes FSM
    def init(self, s):
        return And([s[(i, j)] if (i <= 3 and j <= 3) else Not(s[(i, j)]) for (i, j) in self.cells])

    def trans(self, s, t):
        if self.mode == "sync":
            return And([t[c] == self.rule(s, *c) for c in self.cells])
        ch = {c: Xor(self.rule(s, *c), s[c]) for c in self.cells}   # inestable
        d = {c: Xor(t[c], s[c]) for c in self.cells}                # cambia
        stable = And([Not(ch[c]) for c in self.cells])
        same = And([Not(d[c]) for c in self.cells])
        one = And(PbEq([(d[c], 1) for c in self.cells], 1),
                  And([Or(Not(d[c]), ch[c]) for c in self.cells]))
        return Or(And(stable, same), one)

    def error(self, s):
        return And([Not(s[c]) for c in self.cells])

    def safe(self, s):
        return Not(self.error(s))

    def to_grid(self, m, s):
        G = np.zeros((self.N, self.N), dtype=np.int8)
        for (i, j) in self.cells:
            G[i - 1, j - 1] = 1 if is_true(m.eval(s[(i, j)], model_completion=True)) else 0
        return G

    def lits(self, s, g):
        """Literales que fijan el estado s a la rejilla concreta g."""
        return [s[(i, j)] if g[i - 1, j - 1] else Not(s[(i, j)]) for (i, j) in self.cells]

    # ------------------------------------------------------------------ BMC
    def bmc(self, bad, K, timeout_ms=None):
        """BMC incremental: busca init -> ... -> s_k con bad(s_k), k <= K.
        Devuelve (k, traza) o (None, None)."""
        S = Solver()
        if timeout_ms:
            S.set("timeout", timeout_ms)
        st = [self.declare(0)]
        S.add(self.init(st[0]))
        for k in range(K + 1):
            r = S.check(bad(st[k]))
            if r == sat:
                m = S.model()
                return k, [self.to_grid(m, x) for x in st]
            if r != unsat:
                raise TimeoutError(f"BMC: {r} en k={k}")
            if k < K:
                st.append(self.declare(k + 1))
                S.add(self.trans(st[k], st[k + 1]))
        return None, None

    # ---------------------------------------------------------- k-inducción
    def kinduction_step(self, prop, k, timeout_ms=None):
        """Paso inductivo de la k-inducción: ¿existe s_0..s_k con T, prop en
        s_0..s_{k-1} y ¬prop(s_k)?  Devuelve ("valid", None) si es unsat,
        ("cex", traza) si hay contraejemplo, ("timeout", None) si Z3 no decide."""
        S = Solver()
        if timeout_ms:
            S.set("timeout", timeout_ms)
        st = [self.declare(f"i{x}") for x in range(k + 1)]
        for x in range(k):
            S.add(prop(st[x]), self.trans(st[x], st[x + 1]))
        S.add(Not(prop(st[k])))
        r = S.check()
        if r == unsat:
            return "valid", None
        if r == sat:
            m = S.model()
            return "cex", [self.to_grid(m, x) for x in st]
        return "timeout", None

    def kinduction(self, prop, K, timeout_ms=None):
        """k-inducción para k = 1..K (caso base con BMC hasta k-1)."""
        log = []
        for k in range(1, K + 1):
            kb, tr = self.bmc(lambda s: Not(prop(s)), k - 1, timeout_ms)
            if kb is not None:
                return {"result": "cex", "k": kb, "trace": tr, "log": log}
            r, cex = self.kinduction_step(prop, k, timeout_ms)
            log.append((k, r, cex))
            if r == "valid":
                return {"result": "proved", "k": k, "log": log}
            if r == "timeout":
                return {"result": "timeout", "k": k, "log": log}
        return {"result": "unknown", "k": K, "log": log}

    # ------------------------------------------------- invariantes inductivos
    def trace_invariant(self, states):
        """Inv(s) ≡ s es uno de los estados de la lista."""
        def inv(s):
            return Or([And(self.lits(s, g)) for g in states])
        return inv

    def check_invariant(self, inv, prop, timeout_ms=None):
        """Init→Inv,  Inv∧T→Inv',  Inv→Prop: cada condición se comprueba como unsat
        de su negación.  Resultado por condición: True (probada), False
        (contraejemplo) o None (Z3 no decide dentro del tiempo límite)."""
        s, t = self.declare("a"), self.declare("b")
        res = {}
        for name, f in [("Init → Inv", And(self.init(s), Not(inv(s)))),
                        ("Inv ∧ T → Inv'", And(inv(s), self.trans(s, t), Not(inv(t)))),
                        ("Inv → Prop", And(inv(s), Not(prop(s))))]:
            S = Solver()
            if timeout_ms:
                S.set("timeout", timeout_ms)
            S.add(f)
            r = S.check()
            res[name] = True if r == unsat else (False if r == sat else None)
        return res

    def subst(self, f, s, g):
        """Sustituye en f las variables del estado s por los valores de la rejilla g."""
        return substitute(f, [(s[(i, j)], BoolVal(bool(g[i - 1, j - 1]))) for (i, j) in self.cells])

    def check_trace_invariant(self, states, mu, prop, timeout_ms=None):
        """Prueba el invariante Inv(s) ≡ ∨_{g∈states} s = g separando por casos.
        `states` es la traza síncrona y el sucesor del último estado es states[mu].
        Condiciones suficientes (cada una comprobada con Z3 como unsat):
          * Init → Inv:      Init(s) ∧ s ≠ g_0           (g_0 ∈ Inv)
          * Inv ∧ T → Inv':  para cada i, T(g_i, t) ∧ t ≠ g_{i+1}   (g_{i+1} ∈ Inv);
                             sólo puede tener éxito si T es determinista, como aquí.
          * Inv → Prop:      para cada i, ¬Prop(g_i)
        T(s,t) se construye una sola vez; en cada caso se sustituye s por las
        constantes de g_i (z3.substitute) y la consulta es inmediata.
        Resultado por condición: True / False / None (timeout)."""
        s, t = self.declare("a"), self.declare("b")
        succ = list(range(1, len(states))) + [mu]

        def verdict(*fs):
            S = Solver()
            if timeout_ms:
                S.set("timeout", timeout_ms)
            S.add(*fs)
            r = S.check()
            return True if r == unsat else (False if r == sat else None)

        def combine(vs):
            return False if False in vs else (None if None in vs else True)

        T, P = self.trans(s, t), prop(s)       # se construyen una sola vez
        res = {"Init → Inv": verdict(self.init(s), Not(And(self.lits(s, states[0]))))}
        res["Inv ∧ T → Inv'"] = combine([
            verdict(self.subst(T, s, g), Not(And(self.lits(t, states[i]))))
            for g, i in zip(states, succ)])
        res["Inv → Prop"] = combine([verdict(Not(self.subst(P, s, g))) for g in states])
        return res

    def check_trace(self, trace):
        """Verifica con Z3 que una traza concreta es una ejecución de la FSM:
        Init(s_0) y T(s_x, s_x+1) para cada paso.  Las fórmulas se construyen una
        sola vez; en cada paso se sustituyen los dos estados por constantes y Z3
        simplifica la fórmula a True o False."""
        s, t = self.declare("vs"), self.declare("vt")
        if not is_true(simplify(self.subst(self.init(s), s, trace[0]))):
            return False
        T = self.trans(s, t)
        return all(is_true(simplify(self.subst(self.subst(T, s, a), t, b)))
                   for a, b in zip(trace, trace[1:]))


@app.function
def draw(ax, B, g, title=""):
    # [LLM]
    """Dibuja la rejilla con la frontera.  Colores: frontera viva (gris oscuro),
    frontera muerta (gris claro), célula normal viva (azul), muerta (blanco)."""
    N = g.shape[0]
    P = np.where(B == 1, 3, 2).astype(np.int8)
    P[1:N + 1, 1:N + 1] = g
    cmap = ListedColormap(["#ffffff", "#1f5fbf", "#e4e4e4", "#7a7a7a"])
    ax.imshow(P, cmap=cmap, vmin=0, vmax=3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


@app.function
def draw_trace(B, trace, idx, ncols=6, size=1.9):
    # [LLM]
    idx = list(idx)
    nrows = (len(idx) + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, k in zip(axs.flat, idx):
        ax.axis("on")
        draw(ax, B, trace[k], f"s{k}  ({int(trace[k].sum())} vivas)")
    fig.tight_layout()
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.1 Pruebas del modelo: Z3 frente al simulador

    Antes de verificar propiedades comprobamos que el modelo Z3 y el simulador coinciden:

    * **síncrono**: la traza de BMC de 30 pasos debe ser idéntica a la simulación (el sistema es determinista,
      así que Z3 no tiene elección);
    * **asíncrono**: cada paso de una traza de Z3 debe ser válido para el simulador, y Z3 debe **rechazar**
      trazas manipuladas o trazas síncronas.
    """)
    return


@app.cell
def _(ENCODING, MODO, N, SEED):
    # [LLM] FSM principal según el parámetro MODO, y pruebas cruzadas Z3 <-> simulador
    fsm = GameOfLifeFSM(N, SEED, MODO, ENCODING)
    fsm_sync = GameOfLifeFSM(N, SEED, "sync", ENCODING)
    fsm_async = GameOfLifeFSM(N, SEED, "async", ENCODING)
    sim_states, sim_mu, sim_lam = simulate_sync(N, fsm_sync.B)

    _tests = {}
    # síncrono: forzamos 30 pasos (bad = False nunca se satisface; usamos un estado concreto)
    _k, _tr = fsm_sync.bmc(lambda s: And(fsm_sync.lits(s, sim_states[30])), 30)
    _tests["sync: BMC alcanza la simulación en el paso 30"] = _k == 30
    _tests["sync: traza Z3 == simulación paso a paso"] = all((a == b).all() for a, b in zip(_tr, sim_states))
    _tests["sync: simulación validada por Z3 (check_trace)"] = fsm_sync.check_trace(sim_states[:40])
    # asíncrono: traza aleatoria del simulador validada por Z3
    _rng = np.random.default_rng(0)
    _g, _rand = initial_grid(N), [initial_grid(N)]
    for _ in range(40):
        _U = np.argwhere(rule(_g, fsm_async.B) != _g)
        if len(_U) == 0:
            break
        _u = _U[_rng.integers(len(_U))]
        _g = _g.copy()
        _g[_u[0], _u[1]] ^= 1
        _rand.append(_g)
    _tests["async: traza aleatoria del simulador aceptada por Z3"] = fsm_async.check_trace(_rand)
    _bad = [x.copy() for x in _rand]
    _bad[5][10, 10] ^= 1
    _tests["async: traza manipulada rechazada por Z3"] = not fsm_async.check_trace(_bad)
    _tests["async: traza síncrona rechazada por Z3"] = not fsm_async.check_trace(sim_states[:5])
    mo.md("\n".join(f"* {'✅' if v else '❌'} {k}" for k, v in _tests.items()))
    return fsm, fsm_async, fsm_sync, sim_lam, sim_mu, sim_states


@app.cell
def _(N, SEED, fsm):
    # [LLM] frontera y estado inicial
    _fig, _ax = plt.subplots(figsize=(3.4, 3.4))
    draw(_ax, fsm.B, initial_grid(N), f"Estado inicial, N={N}, semilla={SEED}")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Propiedad (i): nunca se alcanza el estado de error

    ### 5.1 Modo síncrono

    Con la frontera fija el modo síncrono es determinista: hay **una única traza**. Que la propiedad
    valga o no depende, por tanto, de la frontera (de la semilla).
    """)
    return


@app.cell
def _(N, SEED, TIMEOUT_MS, fsm_sync, sim_lam, sim_mu, sim_states):
    # [LLM] BMC hasta una profundidad mayor que la traza completa (prefijo + ciclo)
    _K = sim_mu + sim_lam + 5
    _t = time.time()
    _k, _ = fsm_sync.bmc(fsm_sync.error, _K, TIMEOUT_MS)
    _dt = time.time() - _t
    mo.md(f"""
    **Semilla {SEED}, N={N}.** El simulador encuentra un prefijo de **{sim_mu}** estados seguido de un
    ciclo de longitud **{sim_lam}** (en total {len(sim_states)} estados distintos alcanzables).
    BMC hasta k={_K}: {"**error alcanzable en k=" + str(_k) + "**" if _k is not None else "**ningún error**"}
    ({_dt:.1f} s). Como el BMC ya cubre todo el prefijo y el ciclo, esto es de hecho una prueba, pero la
    hacemos formalmente con $k$-inducción e invariantes.
    """)
    return


@app.cell
def _(N, SEED):
    # [LLM] k-inducción sobre la propiedad tal cual, k = 1..5.  El paso inductivo usa la
    # codificación aritmética: con la pseudo-booleana el paso con k=3 ya no termina en 40 s.
    fsm_kind = GameOfLifeFSM(N, SEED, "sync", "arith")
    kind_res = fsm_kind.kinduction(fsm_kind.safe, 5, timeout_ms=60_000)
    mo.md("\n".join(
        [f"Resultado de la k-inducción: **{kind_res['result']}** (k={kind_res['k']})", ""]
        + [f"* k={k}: paso inductivo → **{r}**" + (f" (vivas en el contraejemplo: {[int(g.sum()) for g in c]})" if c else "")
           for k, r, c in kind_res["log"]]))
    return fsm_kind, kind_res


@app.cell
def _(fsm_kind, kind_res):
    # [LLM] contraejemplo del paso inductivo para k=1 y k=2
    _cex = [(k, c) for k, r, c in kind_res["log"] if r == "cex" and k <= 2]
    _fig, _axs = plt.subplots(1, sum(len(c) for _, c in _cex), figsize=(11, 2.2))
    _n = 0
    for _k, _c in _cex:
        for _x, _g in enumerate(_c):
            draw(_axs[_n], fsm_kind.B, _g, f"k={_k}: s{_x}")
            _n += 1
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **¿Por qué falla la $k$-inducción?** La propiedad "no todas muertas" no es inductiva: el paso
    inductivo encuentra estados **no alcanzables** (rejillas casi aleatorias, que no se parecen a nada que
    salga del bloque $3\times3$ inicial) que cumplen la propiedad durante $k$ pasos y luego mueren. Para
    $k=1$ basta un estado cuyas células vivas están todas aisladas o superpobladas. Que estos estados no
    sean alcanzables se ve directamente: no aparecen en la traza (única) del simulador.

    Aumentar $k$ no ayuda: el paso inductivo pide **cadenas de predecesores** en el Game of Life, una
    búsqueda hacia atrás muy difícil (relacionada con los "Jardines del Edén"), y Z3 siempre encuentra
    alguna cadena de estados inalcanzables que termina en "todas muertas". El coste crece con $k$
    (con N=17 y codificación aritmética: unos 3 s con $k=4$, 21 s con $k=6$ y 41 s con $k=8$) y depende
    mucho de la codificación: con la pseudo-booleana el paso con $k=3$ no termina en 40 s. La $k$-inducción con
    *caminos simples* sería completa aquí con $k$ igual al número de estados de la traza (49), pero con este
    crecimiento no es viable.

    **Invariante más fuerte.** Como el sistema es determinista y finito, el conjunto de estados alcanzables
    es exactamente el conjunto de estados de la traza (prefijo + ciclo):

    $$\mathsf{Inv}(s)\;\equiv\;\bigvee_{g\in\text{traza}}\; s = g$$

    Comprobamos con Z3 las tres condiciones: $\mathsf{Init}\to\mathsf{Inv}$,
    $\mathsf{Inv}\wedge\mathsf{T}\to\mathsf{Inv}'$ y $\mathsf{Inv}\to\neg\mathsf{Error}$. El simulador
    sólo **propone** el invariante; quien lo **prueba** es Z3.

    Lo hacemos de dos formas: con una **consulta única** por condición, y **por casos**: como $\mathsf{Inv}$
    es una disyunción $\bigvee_i s=g_i$, basta probar para cada estado $g_i$ de la traza que
    $\mathsf{T}(g_i,t)\to t=g_{i+1}$ (el sucesor del último es $g_\mu$, inicio del ciclo). Como
    $g_{i+1}\in\mathsf{Inv}$, esto implica $\mathsf{Inv}\wedge\mathsf{T}\to\mathsf{Inv}'$. Todas las consultas
    se sustituyen como constantes en $\mathsf{T}(s,t)$ (construida una sola vez) y cada consulta es inmediata. Del mismo modo, $\mathsf{Init}\to\mathsf{Inv}$ se reduce a $\mathsf{Init}(s)\to s=g_0$.
    Con trazas largas (N=25 tiene 1050 estados) la consulta única no termina en 120 s y la prueba por casos sí
    (ver sección 7).
    """)
    return


@app.cell
def _(TIMEOUT_MS, fsm_sync, sim_mu, sim_states):
    # [LLM] prueba con el invariante de la traza
    inv_sync = fsm_sync.trace_invariant(sim_states)
    _sym = {True: "✅", False: "❌", None: "⏱ timeout"}
    _t = time.time()
    _res = fsm_sync.check_invariant(inv_sync, fsm_sync.safe, TIMEOUT_MS)
    _dt = time.time() - _t
    _t = time.time()
    _res2 = fsm_sync.check_trace_invariant(sim_states, sim_mu, fsm_sync.safe, TIMEOUT_MS)
    _dt2 = time.time() - _t
    mo.md("\n".join(
        [f"| condición | consulta única ({_dt:.1f} s) | por casos ({_dt2:.1f} s) |", "|---|---|---|"]
        + [f"| `{k}` | {_sym[_res[k]]} | {_sym[_res2[k]]} |" for k in _res]
        + ["", "**Propiedad (i) probada** para el modo síncrono." if all(v is True for v in _res2.values())
           else "El invariante no se verifica."]))
    return (inv_sync,)


@app.cell
def _(N, SEED_ERR, TIMEOUT_MS):
    # [LLM] con otra frontera (semilla SEED_ERR) el modo síncrono sí alcanza el error
    _M = GameOfLifeFSM(N, SEED_ERR, "sync", "pb")
    _t = time.time()
    err_k, err_trace = _M.bmc(_M.error, 150, TIMEOUT_MS)
    _dt = time.time() - _t
    _sim, _, _ = simulate_sync(N, _M.B)
    _same = all((a == b).all() for a, b in zip(err_trace, _sim))
    err_fsm = _M
    mo.md(f"""
    **Semilla {SEED_ERR}:** BMC encuentra el error en **k={err_k}** ({_dt:.1f} s).
    La traza coincide con la simulación: {"✅" if _same else "❌"};
    traza válida según el simulador: {"✅" if valid_trace(err_trace, _M.B, "sync") else "❌"}.
    """)
    return err_fsm, err_k, err_trace


@app.cell
def _(err_fsm, err_k, err_trace):
    # [LLM] últimos estados de la traza de error
    draw_trace(err_fsm.B, err_trace, range(max(0, err_k - 5), err_k + 1), ncols=6)
    return


@app.cell
def _(N):
    # [LLM] barrido de semillas (con el simulador, el sistema síncrono es determinista)
    _rows = []
    for _seed in range(200):
        _st, _mu, _lam = simulate_sync(N, make_border(N, _seed))
        _dead = [k for k, g in enumerate(_st) if g.sum() == 0]
        _rows.append((_seed, len(_st), _lam, _dead[0] if _dead else None))
    _errs = [r for r in _rows if r[3] is not None]
    _lens = [r[1] for r in _rows]
    mo.md(f"""
    **Barrido de 200 semillas (N={N}, síncrono):** el error se alcanza en **{len(_errs)}** semillas
    ({", ".join(f"semilla {s} en el paso {d}" for s, _, _, d in _errs)}). En las demás la traza entra en un
    ciclo sin morir. Número de estados de la traza: mediana {int(np.median(_lens))}, máximo {max(_lens)}.
    La propiedad (i) en modo síncrono **depende de la frontera**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.2 Modo asíncrono

    Ahora la transición es no determinista. BMC busca una ejecución que llegue a $\mathsf{Error}$.
    """)
    return


@app.cell
def _(N, SEED, TIMEOUT_MS, fsm_async):
    # [LLM] BMC en modo asíncrono
    _t = time.time()
    async_err_k, async_err_trace = fsm_async.bmc(fsm_async.error, 12, TIMEOUT_MS)
    _dt = time.time() - _t
    mo.md(f"""
    **Semilla {SEED}, N={N}:** BMC encuentra el error en **k={async_err_k}** pasos ({_dt:.1f} s).
    Traza válida según el simulador: {"✅" if valid_trace(async_err_trace, fsm_async.B, "async") else "❌"}.
    Células vivas en cada paso: {[int(g.sum()) for g in async_err_trace]}.
    """)
    return async_err_k, async_err_trace


@app.cell
def _(async_err_k, async_err_trace, fsm_async):
    # [LLM]
    draw_trace(fsm_async.B, async_err_trace, range(async_err_k + 1), ncols=5)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    El contraejemplo mata las 9 células del bloque **una a una**. Es posible porque en modo asíncrono
    sólo cambia una célula por paso, y el orden se puede elegir para que cada célula muera (por aislamiento
    o por superpoblación) antes de que nazca ninguna otra. 9 es el mínimo posible (hay que matar 9 células
    y cada paso cambia una), y BMC lo encuentra porque explora las profundidades en orden creciente.

    Esto depende de la frontera: si una célula del bloque junto al borde tuviera 2 ó 3 vecinos vivos en la
    frontera, no podría morir estando sola. Comprobamos varias semillas:
    """)
    return


@app.cell
def _(N, TIMEOUT_MS):
    # [LLM] barrido de semillas en modo asíncrono (BMC hasta 12 pasos)
    _rows = []
    for _seed in range(8):
        _M = GameOfLifeFSM(N, _seed, "async", "pb")
        _t = time.time()
        _k, _ = _M.bmc(_M.error, 12, TIMEOUT_MS)
        _rows.append(f"| {_seed} | {_k if _k is not None else '— (no hasta 12)'} | {time.time() - _t:.1f} |")
    mo.md("| semilla | k del error | tiempo (s) |\n|---|---|---|\n" + "\n".join(_rows))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Conclusión (i):** en modo **asíncrono** la propiedad es **falsa** (error en 9 pasos en todas las
    semillas probadas). En modo **síncrono** depende de la frontera: con la semilla principal se **prueba**
    con el invariante de la traza, y con la semilla 197 es **falsa** (error en el paso 102).

    ## 6. Propiedad (ii): ninguna célula permanentemente muerta ni permanentemente viva

    Para cada célula $c$:

    * *$c$ siempre muerta* ⇔ no hay estado alcanzable con $s_c$ viva. Se **refuta** con un testigo (traza en
      que $c$ está viva) y se **prueba** con un invariante $\mathsf{Inv}$ tal que $\mathsf{Inv}\wedge s_c$ es
      insatisfacible.
    * *$c$ siempre viva*: análogo con $\neg s_c$.

    ### 6.1 Modo síncrono

    Reutilizamos el invariante $\mathsf{Inv}$ de la sección 5.1 (ya probado inductivo):
    """)
    return


@app.function
def cells_never(M, inv, alive):
    # [LLM]
    """Células que NUNCA están vivas (alive=True) o NUNCA muertas (alive=False) en
    los estados alcanzables: c lo es sse inv(s) ∧ (s_c == alive) es insatisfacible."""
    s = M.declare("p")
    S = Solver()
    S.add(inv(s))
    return [c for c in M.cells if S.check(s[c] if alive else Not(s[c])) == unsat]


@app.cell
def _(N, fsm_sync, inv_sync, sim_states):
    # [LLM]
    never_alive = cells_never(fsm_sync, inv_sync, True)
    never_dead = cells_never(fsm_sync, inv_sync, False)
    _ever = np.zeros((N, N), dtype=np.int8)
    for _g in sim_states:
        _ever |= _g
    _fig, _ax = plt.subplots(figsize=(3.6, 3.6))
    _m = np.zeros((N, N), dtype=np.int8)
    for (_i, _j) in never_alive:
        _m[_i - 1, _j - 1] = 1
    draw(_ax, fsm_sync.B, 1 - _m, "Azul: células que llegan a estar vivas")
    mo.vstack([mo.md(f"""
    * Células **nunca vivas** (probado por Z3): **{len(never_alive)} de {N * N}**; el simulador da
      {N * N - int(_ever.sum())} ({"coincide ✅" if N * N - int(_ever.sum()) == len(never_alive) else "no coincide ❌"}).
    * Células **nunca muertas**: **{len(never_dead)}**.

    La propiedad (ii) es **falsa** en modo síncrono: la mayoría de las células no nacen nunca.
    """), _fig])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.2 Modo asíncrono

    **"Ninguna célula siempre viva"** es inmediato: las células de fuera del bloque están muertas en el estado
    inicial, y las 9 del bloque mueren en la traza de error de la sección 5.2.

    **"Ninguna célula siempre muerta"** exige un testigo por célula. BMC da la **profundidad mínima** a la
    que nace cada célula, pero su coste crece rápido con la profundidad (con N=17 llega a unas 50 células en
    profundidad 10, en más de un minuto), y las células lejanas necesitan trazas de más de 100 pasos.
    Usamos por eso dos técnicas:

    1. **BMC con cobertura** para las células cercanas (profundidad mínima exacta).
    2. **Simulación guiada + validación Z3** para el resto: ejecuciones aleatorias del simulador, sesgadas
       a hacer nacer células cerca de una célula objetivo. Cada traza encontrada se **verifica con Z3**
       (`check_trace`: Z3 evalúa $\mathsf{Init}(s_0)$ y cada $\mathsf{T}(s_x,s_{x+1})$ con los valores concretos),
       así que es un testigo formal de que esas células no están siempre muertas.
    """)
    return


@app.function
def cover_bmc(M, K, timeout_ms=None):
    # [LLM]
    """BMC con cobertura: en cada profundidad k pide 'alguna célula aún no
    cubierta está viva en s_k'; cada modelo cubre todas las células vivas en
    algún estado de su traza.  Devuelve {célula: profundidad}."""
    S = Solver()
    if timeout_ms:
        S.set("timeout", timeout_ms)
    st = [M.declare(0)]
    S.add(M.init(st[0]))
    found = {}
    for k in range(K + 1):
        while True:
            rest = [c for c in M.cells if c not in found]
            if not rest or S.check(Or([st[k][c] for c in rest])) != sat:
                break
            m = S.model()
            for x, s in enumerate(st):
                for c in rest:
                    if c not in found and is_true(m.eval(s[c], model_completion=True)):
                        found[c] = x
        if k < K:
            st.append(M.declare(k + 1))
            S.add(M.trans(st[k], st[k + 1]))
    return found


@app.function
def guided_run(N, B, target, rng, steps=3000, p_bias=0.8):
    # [LLM]
    """Ejecución asíncrona aleatoria (opción B) sesgada a hacer nacer células
    cercanas a `target` (índices 0-based).  Devuelve la traza si `target`
    llega a estar viva, si no None."""
    g = initial_grid(N)
    tr = [g]
    if g[target]:
        return tr
    for _ in range(steps):
        R = rule(g, B)
        U = np.argwhere(R != g)
        if len(U) == 0:
            return None
        births = [u for u in U if g[u[0], u[1]] == 0]
        if births and rng.random() < p_bias:
            d = [abs(u[0] - target[0]) + abs(u[1] - target[1]) for u in births]
            m = min(d)
            cand = [b for b, x in zip(births, d) if x <= m + 1]
            u = cand[rng.integers(len(cand))]
        else:
            u = U[rng.integers(len(U))]
        g = g.copy()
        g[u[0], u[1]] ^= 1
        tr.append(g)
        if g[target]:
            return tr
    return None


@app.function
def cover_guided(M, seed=0, tries=50):
    # [LLM]
    """Cubre todas las células con testigos de la simulación guiada.
    Devuelve (matriz de cobertura, lista de testigos)."""
    N, rng = M.N, np.random.default_rng(seed)
    ever, wit = np.zeros((N, N), dtype=bool), []
    for i in range(N):
        for j in range(N):
            if ever[i, j]:
                continue
            for _ in range(tries):
                tr = guided_run(N, M.B, (i, j), rng)
                if tr:
                    wit.append(tr)
                    for g in tr:
                        ever |= g.astype(bool)
                    break
    return ever, wit


@app.cell
def _(N, fsm_async):
    # [LLM] 1) BMC con cobertura hasta profundidad 5
    _t = time.time()
    near = cover_bmc(fsm_async, 5)
    _dt_bmc = time.time() - _t
    # [LLM] 2) simulación guiada + validación Z3
    _t = time.time()
    ever_async, witnesses = cover_guided(fsm_async)
    _dt_sim = time.time() - _t
    _t = time.time()
    _ok = all(fsm_async.check_trace(tr) for tr in witnesses)
    _dt_z3 = time.time() - _t
    _far = next(tr for tr in witnesses if tr[-1][N - 1, N - 1] or any(g[N - 1, N - 1] for g in tr))
    _first = next(x for x, g in enumerate(_far) if g[N - 1, N - 1])

    _fig, _axs = plt.subplots(1, 2, figsize=(8, 3.8))
    _D = np.full((N, N), np.nan)
    for (_i, _j), _k in near.items():
        _D[_i - 1, _j - 1] = _k
    _im = _axs[0].imshow(_D, cmap="viridis")
    _axs[0].set_title("BMC: profundidad mínima de nacimiento (k ≤ 5)", fontsize=9)
    _fig.colorbar(_im, ax=_axs[0], fraction=0.046)
    draw(_axs[1], fsm_async.B, _far[_first], f"Testigo: ({N},{N}) viva en el paso {_first}")
    _fig.tight_layout()
    mo.vstack([mo.md(f"""
    * BMC con cobertura (k ≤ 5): **{len(near)}** células con profundidad mínima ({_dt_bmc:.1f} s).
    * Simulación guiada: **{int(ever_async.sum())} de {N * N}** células llegan a estar vivas, con
      **{len(witnesses)}** trazas (la más larga de {max(len(t) for t in witnesses) - 1} pasos) en {_dt_sim:.1f} s.
    * Validación Z3 de todos los testigos: {"✅ todos válidos" if _ok else "❌"} ({_dt_z3:.1f} s).
    * La esquina más lejana ({N},{N}) nace en el paso **{_first}** de un testigo.

    **Conclusión (ii), modo asíncrono:** {"ninguna célula está siempre muerta ni siempre viva: la propiedad es **verdadera**." if ever_async.all() and _ok else "hay células sin testigo."}
    """), _fig])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Escalabilidad

    Repetimos las pruebas con $N = 17, 20, 25, 30$ (semilla principal) y medimos los tiempos:

    * **BMC** con profundidad fija ($k=10$ y $k=20$) en modo síncrono, con las dos codificaciones del conteo;
    * **paso inductivo** de la $k$-inducción ($k=1,2$, codificación aritmética);
    * **invariante de la traza** (cuando el modo síncrono es seguro) y su número de estados;
    * **BMC del error** en modo asíncrono;
    * **cobertura** de la propiedad (ii) asíncrona: simulación guiada y validación Z3.

    Al cambiar $N$ cambia la frontera (hay más valores aleatorios), así que también cambia el resultado y
    no sólo el tiempo: por eso se registra también el resultado. Límite de 120 s por consulta.

    El cálculo completo tarda varios minutos. La tabla se lee de `bench_ex1.json` si existe; el botón
    vuelve a ejecutarlo.
    """)
    return


@app.function
def run_benchmark(Ns=(17, 20, 25, 30), seed=1, timeout_ms=120_000):
    # [LLM]
    def T(f):
        t = time.time()
        r = f()
        return r, round(time.time() - t, 2)

    rows = []
    for N in Ns:
        row = {"N": N}
        M = GameOfLifeFSM(N, seed, "sync", "pb")
        (st, mu, lam), row["sim (s)"] = T(lambda: simulate_sync(N, M.B))
        row["estados traza"] = len(st)
        row["error sync"] = any(g.sum() == 0 for g in st)
        for k in (10, 20):
            for enc in ("pb", "arith"):
                MM = GameOfLifeFSM(N, seed, "sync", enc)
                try:
                    _, row[f"BMC k={k} {enc} (s)"] = T(lambda: MM.bmc(MM.error, k, timeout_ms))
                except TimeoutError:
                    row[f"BMC k={k} {enc} (s)"] = "TO"
        MA = GameOfLifeFSM(N, seed, "sync", "arith")
        for k in (1, 2):
            (r, _), t = T(lambda: MA.kinduction_step(MA.safe, k, timeout_ms))
            row[f"paso k-ind k={k} (s)"] = t if r != "timeout" else "TO"
        if not row["error sync"]:
            r, row["invariante único (s)"] = T(lambda: M.check_invariant(M.trace_invariant(st), M.safe, timeout_ms))
            row["invariante único"] = "ok" if all(v is True for v in r.values()) else (
                "fallo" if False in r.values() else "timeout")
            r, row["invariante por casos (s)"] = T(lambda: M.check_trace_invariant(st, mu, M.safe, timeout_ms))
            row["invariante por casos"] = "ok" if all(v is True for v in r.values()) else (
                "fallo" if False in r.values() else "timeout")
        A = GameOfLifeFSM(N, seed, "async", "pb")
        try:
            (k, _), row["BMC error async (s)"] = T(lambda: A.bmc(A.error, 12, timeout_ms))
            row["k error async"] = k
        except TimeoutError:
            row["BMC error async (s)"] = "TO"
        (ever, wit), row["cobertura sim (s)"] = T(lambda: cover_guided(A))
        row["células cubiertas"] = f"{int(ever.sum())}/{N * N}"
        ok, row["validación Z3 (s)"] = T(lambda: all(A.check_trace(tr) for tr in wit))
        row["testigos ok"] = ok
        rows.append(row)
    return rows


@app.cell
def _():
    bench_btn = mo.ui.run_button(label="Ejecutar el benchmark (varios minutos)")
    bench_btn
    return (bench_btn,)


@app.cell
def _(bench_btn):
    # [LLM]
    _path = mo.notebook_dir() / "bench_ex1.json" if mo.notebook_dir() else Path("bench_ex1.json")
    if bench_btn.value:
        bench = run_benchmark()
        _path.write_text(json.dumps(bench, indent=1))
    elif _path.exists():
        bench = json.loads(_path.read_text())
    else:
        bench = None
    mo.ui.table(bench, selection=None) if bench else mo.md("*(sin resultados: pulsa el botón)*")
    return (bench,)


@app.cell
def _(bench):
    # [LLM] gráfica de tiempos frente a N
    mo.stop(not bench)
    _Ns = [r["N"] for r in bench]
    _fig, _ax = plt.subplots(figsize=(7, 4))
    for _key in ["BMC k=20 pb (s)", "BMC k=20 arith (s)", "paso k-ind k=2 (s)",
                 "BMC error async (s)", "validación Z3 (s)", "invariante por casos (s)"]:
        _pts = [(r["N"], r[_key]) for r in bench if isinstance(r.get(_key), (int, float))]
        if _pts:
            _ax.plot(*zip(*_pts), marker="o", label=_key.replace(" (s)", ""))
    _ax.set_yscale("log")
    _ax.set_xlabel("N")
    _ax.set_ylabel("tiempo (s, escala log)")
    _ax.set_xticks(_Ns)
    _ax.grid(alpha=0.3)
    _ax.legend(fontsize=8)
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Análisis de la escalabilidad** (resultados guardados en `bench_ex1.json`):

    * **BMC síncrono** escala bien: con profundidad fija el tiempo crece aproximadamente con el número de
      variables ($N^2$). La codificación pseudo-booleana es unas 2 veces más rápida que la aritmética.
    * **Paso inductivo** ($k=1,2$): crece de forma moderada con $N$, pero el problema está en $k$, no en $N$
      (sección 5.1).
    * **Invariante de la traza:** el número de estados de la traza crece con $N$ (49, 659, 1050 y 1910 con la
      semilla 1). La **consulta única** deja de terminar en 120 s a partir de N=25; la prueba **por casos**
      sigue funcionando hasta N=30 (unos 100 s), con un coste lineal en el número de estados.
    * **BMC asíncrono del error:** aunque el contraejemplo sólo tiene 9 pasos, el no determinismo cuesta mucho:
      unos 9 s con N=17, 48 s con N=25 y más de 120 s (timeout) con N=30.
    * **Propiedad (ii) asíncrona:** la simulación guiada encuentra testigos para todas las células en menos
      de 1 s incluso con N=30; el coste está en la validación con Z3, lineal en el número total de pasos de
      los testigos.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Conclusiones

    | Propiedad | Síncrono | Asíncrono (opción B) |
    |---|---|---|
    | (i) nunca error | depende de la frontera: **probada** con el invariante de la traza (semilla 1); **falsa** con la semilla 197 (paso 102) | **falsa**: el bloque muere en 9 pasos |
    | (ii) nunca siempre muerta / viva | **falsa**: la mayoría de las células no nacen nunca (probado con el invariante) | **verdadera**: testigos validados por Z3 para todas las células |

    * La **$k$-inducción** directa falla para todos los $k$ probados (1 a 5): la propiedad no es inductiva y
      los contraejemplos del paso inductivo son estados inalcanzables. El coste de la búsqueda hacia atrás
      (predecesores) crece rápidamente con $k$.
    * En modo síncrono el sistema es determinista y el **invariante "el estado es uno de los de la traza"**
      cierra la prueba: lo propone el simulador y lo verifica Z3.
    * En modo asíncrono BMC escala mal con el no determinismo (el error de 9 pasos ya no se encuentra en 120 s
      con N=30) y con la profundidad. La **simulación guiada validada por Z3** es la que permite cubrir todas
      las células, también con N=30.
    * Para escalar, lo decisivo no es el solver sino **cómo se plantean las consultas**: separar por casos
      una disyunción grande, o sustituir estados concretos en fórmulas construidas una sola vez.
    * Las dos codificaciones del conteo se comportan de forma distinta: la pseudo-booleana es unas 2 veces más
      rápida en BMC hacia delante, mientras que en el paso inductivo (hacia atrás) sólo la aritmética es viable.
    """)
    return


if __name__ == "__main__":
    app.run()
