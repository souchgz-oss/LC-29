import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    # [LLM] Código generado con Claude (Anthropic, Claude Opus 5.5) — ver nota sobre LLM.
    import heapq
    import itertools
    import json
    import random
    import time
    from collections import deque
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    from z3 import (Z3_OP_UNINTERPRETED, And, Bool, BoolSort, BoolVal, ForAll, Function, If,
                    Implies, Int, IntSort, IntVal, Not, Or, Solver, SolverFor, Sum, Tactic, Then,
                    is_and, is_app, is_bool, is_const, is_eq, is_false, is_ge, is_gt, is_implies,
                    is_int_value, is_le, is_lt, is_not, is_or, is_quantifier, is_true, sat,
                    simplify, substitute, substitute_vars, unsat)

    # [LLM] reglas de transición (la última sólo en la variante con recuperación)
    REGLAS = ("pedir", "entrar", "salir", "pasar", "regenerar")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TP3 · Ejercicio 1 — Exclusión mutua en un anillo con testigo

    **Lógica Computacional 2026-2027** · Grupo G29

    > **Uso de LLM.** Todo el código Python de este notebook fue generado por
    > **Claude (Anthropic, modelo Claude Opus 5.5)** a partir de las decisiones de
    > modelado discutidas por el grupo con el LLM (sección 2) y fue probado por el grupo.
    > Las celdas generadas están marcadas con el comentario `# [LLM]`.
    > Diálogo completo con el LLM: **[ https://claude.ai/share/55477c5b-d746-4c5c-b535-fb4311ed5dce ]**.

    ## 1. El problema

    $N$ procesos están dispuestos en anillo. El proceso $i$ tiene tres variables booleanas: $w_i$ (a la espera),
    $c_i$ (en la sección crítica) y $t_i$ (tiene el testigo). En el estado inicial todos los procesos están
    inactivos y sólo el proceso $0$ tiene el testigo. En cada transición se mueve **un único** proceso $i$, con
    una de las reglas:

    * **pedir**: un proceso inactivo pasa a estar a la espera;
    * **entrar**: un proceso a la espera y con testigo entra en la sección crítica;
    * **salir**: un proceso en la sección crítica pasa a inactivo y el testigo pasa al proceso $(i+1)\bmod N$;
    * **pasar**: un proceso inactivo con testigo lo entrega al proceso $(i+1)\bmod N$.

    El estado de error es $\bigvee_{i<j} c_i\wedge c_j$: dos procesos a la vez en la sección crítica.

    Se pide:

    1. construir el SFOTS proposicional en Z3, parametrizado por $N$;
    2. mostrar que la $k$-inducción del TP2 falla para $k$ pequeño (incluso con trazas simples), presentar el
       contraejemplo al paso inductivo y explicar por qué no es alcanzable;
    3. verificar la seguridad con **PDR** y con el algoritmo de **interpolantes e invariantes** (interpolantes
       calculados con **CHCs**), extraer el invariante inductivo y verificarlo de forma independiente;
    4. en la variante en la que un proceso a la espera y sin testigo puede **regenerar** uno, detectar la
       inseguridad con ambos algoritmos y presentar una traza de error obtenida con **BMC**;
    5. comparar, para $N$ creciente, PDR, interpolantes y **Spacer**: tiempo, iteraciones y tamaño del invariante.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Decisiones de modelado

    **Estado.** $3N$ variables $w_i, c_i, t_i$. *Inactivo* significa $\neg w_i\wedge\neg c_i$.

    **Reglas** (guarda → efecto; todas las demás variables se mantienen: *frame conditions*), con $j=(i+1)\bmod N$:

    | regla | guarda | efecto |
    |---|---|---|
    | pedir | $\neg w_i\wedge\neg c_i$ | $w_i'=1$ |
    | entrar | $w_i\wedge t_i$ | $w_i'=0,\ c_i'=1$ (conserva el testigo) |
    | salir | $c_i$ | $c_i'=0,\ t_i'=0,\ t_j'=1$ |
    | pasar | $\neg w_i\wedge\neg c_i\wedge t_i$ | $t_i'=0,\ t_j'=1$ |
    | regenerar *(sólo apartado 4)* | $w_i\wedge\neg t_i$ | $t_i'=1$ |

    * Un proceso inactivo con testigo puede **pedir** o **pasar** (elección no determinista).
    * Un proceso a la espera sin testigo no puede hacer nada hasta que le llegue el testigo.
    * $\mathsf{T}(s,s')$ es la disyunción de las $4N$ (o $5N$) reglas. No hace falta *stutter*: siempre hay
      algún movimiento posible.
    * $N\ge2$: con $N=1$, *salir* y *pasar* asignarían a $t_0'$ los valores $0$ y $1$ a la vez (y el error,
      una disyunción vacía, sería imposible).
    * La guarda de **regenerar** es **local**: un proceso no puede saber si el testigo se ha perdido de verdad.

    **Dos codificaciones.** El mismo constructor genera las variables como `Bool` o como `Int` con dominio
    $\{0,1\}$ (restricción $0\le x\le1$ en $\mathsf{Init}$ y en $\mathsf{T}$). Con `Int` (aritmética lineal
    entera, como el PDR del curso) "exactamente un testigo" es simplemente $\sum_i t_i=1$; con `Bool` es una
    restricción de cardinalidad.

    **Error.** $\bigvee_{i<j}c_i\wedge c_j$, con $O(N^2)$ términos (sin cardinalidades, que se integran peor con
    PDR e interpolantes).

    **Herramientas.** Z3 (BMC, $k$-inducción, comprobación de invariantes, Spacer/CHCs), una implementación propia
    de PDR y del algoritmo de interpolantes, y un **simulador en Python** que sirve de referencia independiente.
    """)
    return


@app.cell
def _():
    # [LLM] Parámetros
    N_MAIN = 3          # N para los ejemplos detallados
    TIMEOUT_S = 60      # límite por algoritmo en las pruebas interactivas
    return N_MAIN, TIMEOUT_S


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Simulador (modelo de referencia)

    Estados como tuplas $(w,c,t)$ de $0/1$. `sim_sucesores` aplica las reglas en Python, `explorar` recorre en
    anchura todo el espacio alcanzable (y devuelve una traza de error mínima si la hay) y `reproducir` valida
    una traza paso a paso. No usa Z3, así que sirve para comprobar de forma independiente lo que diga el solver.
    """)
    return


@app.function
def sim_init(N):
    # [LLM]
    return ((0,) * N, (0,) * N, (1,) + (0,) * (N - 1))


@app.function
def sim_error(st):
    # [LLM]
    return sum(st[1]) >= 2


@app.function
def cambiar(st, cambios):
    # [LLM]
    d = {"w": list(st[0]), "c": list(st[1]), "t": list(st[2])}
    for vec, k, v in cambios:
        d[vec][k] = v
    return (tuple(d["w"]), tuple(d["c"]), tuple(d["t"]))


@app.function
def sim_sucesores(N, st, recuperacion=False):
    # [LLM]
    """Sucesores de st = (w, c, t): lista de (i, regla, st')."""
    w, c, t = st
    out = []
    for i in range(N):
        j = (i + 1) % N
        inactivo = not w[i] and not c[i]
        if inactivo:
            out.append((i, "pedir", cambiar(st, [("w", i, 1)])))
        if w[i] and t[i]:
            out.append((i, "entrar", cambiar(st, [("w", i, 0), ("c", i, 1)])))
        if c[i]:
            out.append((i, "salir", cambiar(st, [("c", i, 0), ("t", i, 0), ("t", j, 1)])))
        if inactivo and t[i]:
            out.append((i, "pasar", cambiar(st, [("t", i, 0), ("t", j, 1)])))
        if recuperacion and w[i] and not t[i]:
            out.append((i, "regenerar", cambiar(st, [("t", i, 1)])))
    return out


@app.function
def explorar(N, recuperacion=False, max_estados=2_000_000):
    # [LLM]
    """BFS sobre el espacio de estados.  Devuelve (alcanzables, traza_error_mínima | None)."""
    ini = sim_init(N)
    padre = {ini: None}
    cola = deque([ini])
    while cola:
        st = cola.popleft()
        if sim_error(st):
            tr = [st]
            while padre[tr[-1]] is not None:
                tr.append(padre[tr[-1]])
            return set(padre), tr[::-1]
        for _, _, nx in sim_sucesores(N, st, recuperacion):
            if nx not in padre:
                padre[nx] = st
                cola.append(nx)
                if len(padre) > max_estados:
                    raise RuntimeError("demasiados estados")
    return set(padre), None


@app.function
def reproducir(N, traza, recuperacion=False):
    # [LLM]
    """Valida una traza con el simulador.  Devuelve (ok, [(i, regla)], motivo)."""
    if traza[0] != sim_init(N):
        return False, [], "el primer estado no es el inicial"
    pasos = []
    for k, (u, v) in enumerate(zip(traza, traza[1:])):
        m = [(i, r) for i, r, nx in sim_sucesores(N, u, recuperacion) if nx == v]
        if not m:
            return False, pasos, f"paso {k + 1}: ninguna regla lleva de s{k} a s{k + 1}"
        pasos.append(m[0])
    return True, pasos, ""


@app.function
def todos_los_estados(N):
    # [LLM]
    for bits in itertools.product((0, 1), repeat=3 * N):
        yield (bits[:N], bits[N:2 * N], bits[2 * N:])


@app.function
def regla_entre(N, u, v, rec):
    # [LLM]
    m = [(i, r) for i, r, nx in sim_sucesores(N, u, rec) if nx == v]
    return f"p{m[0][0]} {m[0][1]}" if m else "?"


@app.function
def celda(st, i):
    # [LLM]
    w, c, t = st[0][i], st[1][i], st[2][i]
    s = ("W" if w else "") + ("C" if c else "")
    return (s or "·") + (" ●" if t else "")


@app.function
def tabla_traza(N, tr, rec=False):
    # [LLM]
    """Traza en markdown: una columna por proceso (W = espera, C = sección crítica, ● = testigo)."""
    cab = "| paso | regla | " + " | ".join(f"p{i}" for i in range(N)) + " | nº testigos | error |\n"
    cab += "|---|---|" + "---|" * N + "---|---|\n"
    filas = []
    for k, st in enumerate(tr):
        r = "—" if k == 0 else regla_entre(N, tr[k - 1], st, rec)
        filas.append(f"| {k} | {r} | " + " | ".join(celda(st, i) for i in range(N))
                     + f" | {sum(st[2])} | {'**sí**' if sim_error(st) else 'no'} |")
    return cab + "\n".join(filas)


@app.cell
def _():
    # [LLM] espacio de estados alcanzable
    _filas = []
    for _N in range(2, 11):
        _R, _ = explorar(_N)
        _, _tr = explorar(_N, recuperacion=True)
        _filas.append(f"| {_N} | {2 ** (3 * _N)} | {len(_R)} | {3 * _N * 2 ** (_N - 1)} | "
                      f"{'✅' if all(sum(s[2]) == 1 for s in _R) else '❌'} | "
                      f"{'✅' if all(c <= t for s in _R for c, t in zip(s[1], s[2])) else '❌'} | {len(_tr) - 1} |")
    mo.md("| N | estados posibles | alcanzables | 3N·2^(N−1) | un solo testigo | c_i → t_i | error con regeneración (pasos) |\n"
          "|---|---|---|---|---|---|---|\n" + "\n".join(_filas) + """

    En todos los estados alcanzables hay **exactamente un testigo** y quien está en la sección crítica lo tiene.
    El número de alcanzables es exactamente $3N\\cdot2^{N-1}$ ($N$ posiciones del testigo, su dueño inactivo, a
    la espera o en la sección crítica, y los otros $N-1$ inactivos o a la espera): una fracción ínfima de los
    $2^{3N}$ estados posibles. En la variante con regeneración el error se alcanza siempre en **5** pasos.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. (1) El SFOTS en Z3

    $$\mathsf{Init}(s)\equiv\bigwedge_i\neg w_i\wedge\bigwedge_i\neg c_i\wedge t_0\wedge\bigwedge_{i\ge1}\neg t_i
    \qquad
    \mathsf{T}(s,s')\equiv\bigvee_{i<N}\ \bigvee_{r\in\text{reglas}}\big(\mathsf{guarda}_r^i(s)\wedge\mathsf{efecto}_r^i(s,s')\wedge\mathsf{frame}_r^i(s,s')\big)
    \qquad
    \mathsf{Error}(s)\equiv\bigvee_{i<j}c_i\wedge c_j$$

    La clase incluye también BMC, el paso inductivo de la $k$-inducción (con la opción de **caminos simples** y de
    restringir el primer estado) y la comprobación de invariantes, con la misma estructura que en el TP2.
    """)
    return


@app.class_definition
class AnilloSFOTS:
    # [LLM]
    """SFOTS del anillo con testigo.  modo = "int" (Int 0/1) o "bool"."""

    def __init__(self, N, modo="int", recuperacion=False):
        assert N >= 2, "con N = 1 salir/pasar se asignan a sí mismos (y no hay error posible)"
        assert modo in ("int", "bool")
        self.N, self.modo, self.rec = N, modo, recuperacion
        self.reglas = REGLAS if recuperacion else REGLAS[:4]

    # ------------------------------------------------------------ variables
    def declare(self, k):
        mk = Int if self.modo == "int" else Bool
        return {v: [mk(f"{v}{i}_{k}") for i in range(self.N)] for v in "wct"}

    def vars(self, s):
        return s["w"] + s["c"] + s["t"]

    def sort(self):
        return IntSort() if self.modo == "int" else BoolSort()

    def on(self, x):
        return x == 1 if self.modo == "int" else x

    def off(self, x):
        return x == 0 if self.modo == "int" else Not(x)

    def lit(self, x, v):
        return self.on(x) if v else self.off(x)

    def const(self, v):
        return IntVal(int(v)) if self.modo == "int" else BoolVal(bool(v))

    def dom(self, s):
        if self.modo == "bool":
            return BoolVal(True)
        return And([And(0 <= x, x <= 1) for x in self.vars(s)])

    def num(self, xs):
        return Sum(xs) if self.modo == "int" else Sum([If(x, 1, 0) for x in xs])

    # ---------------------------------------------------------- componentes
    def init(self, s):
        N = self.N
        return And(self.dom(s), *[self.off(s["w"][i]) for i in range(N)],
                   *[self.off(s["c"][i]) for i in range(N)],
                   self.on(s["t"][0]), *[self.off(s["t"][i]) for i in range(1, N)])

    def regla(self, s, t, i, r):
        """Guarda ∧ efecto ∧ "frame" (el resto no cambia)."""
        j = (i + 1) % self.N
        w, c, tk = s["w"][i], s["c"][i], s["t"][i]
        guarda, cambios = {
            "pedir":     (And(self.off(w), self.off(c)),            {("w", i): 1}),
            "entrar":    (And(self.on(w), self.on(tk)),             {("w", i): 0, ("c", i): 1}),
            "salir":     (self.on(c),                               {("c", i): 0, ("t", i): 0, ("t", j): 1}),
            "pasar":     (And(self.off(w), self.off(c), self.on(tk)), {("t", i): 0, ("t", j): 1}),
            "regenerar": (And(self.on(w), self.off(tk)),            {("t", i): 1}),
        }[r]
        efecto = [t[v][k] == self.const(b) for (v, k), b in cambios.items()]
        frame = [t[v][k] == s[v][k] for v in "wct" for k in range(self.N) if (v, k) not in cambios]
        return And(guarda, *efecto, *frame)

    def trans(self, s, t):
        return And(self.dom(s), self.dom(t),
                   Or([self.regla(s, t, i, r) for i in range(self.N) for r in self.reglas]))

    def error(self, s):
        c = s["c"]
        return Or([And(self.on(c[i]), self.on(c[j]))
                   for i in range(self.N) for j in range(i + 1, self.N)])

    def safe(self, s):
        return Not(self.error(s))

    # ------------------------------------------------------- invariantes
    def un_testigo(self, s):
        return self.num(s["t"]) == 1

    def sc_con_testigo(self, s):
        return And([Implies(self.on(s["c"][i]), self.on(s["t"][i])) for i in range(self.N)])

    def inv(self, s):
        """Inv ≡ (exactamente un testigo) ∧ ⋀ (c_i → t_i)"""
        return And(self.un_testigo(s), self.sc_con_testigo(s))

    # --------------------------------------------------------- utilidades
    def value(self, m, s):
        def g(x):
            v = m.eval(x, model_completion=True)
            return v.as_long() if self.modo == "int" else int(is_true(v))
        return tuple(tuple(g(x) for x in s[v]) for v in "wct")

    def value_of(self, m, x):
        v = m.eval(x, model_completion=True)
        return v.as_long() if self.modo == "int" else int(is_true(v))

    def concreto(self, s, st):
        return And([self.lit(x, b) for x, b in zip(self.vars(s), sum(st, ()))])

    def evaluar(self, f, s, st):
        """Evalúa una fórmula sobre las variables de s en el estado concreto st."""
        return is_true(simplify(substitute(
            f, [(x, self.const(b)) for x, b in zip(self.vars(s), sum(st, ()))])))

    def solver(self, timeout_ms=None):
        S = Solver()
        if timeout_ms:
            S.set("timeout", int(timeout_ms))
        return S

    def distintos(self, s, t):
        return Or([x != y for x, y in zip(self.vars(s), self.vars(t))])

    # ---------------------------------------------------------------- BMC
    def bmc(self, bad, K, timeout_ms=None):
        S = self.solver(timeout_ms)
        st = [self.declare(0)]
        S.add(self.init(st[0]))
        for k in range(K + 1):
            r = S.check(bad(st[k]))
            if r == sat:
                m = S.model()
                return k, [self.value(m, x) for x in st]
            if r != unsat:
                raise TimeoutError(f"BMC: {r} en k={k}")
            if k < K:
                st.append(self.declare(k + 1))
                S.add(self.trans(st[k], st[k + 1]))
        return None, None

    # -------------------------------------------------------- k-inducción
    def kind_step(self, prop, k, simple=False, extra=None, timeout_ms=None):
        """prop(s_0..s_{k-1}) ∧ T ∧ ¬prop(s_k) [∧ caminos simples] [∧ extra(s_0)]."""
        S = self.solver(timeout_ms)
        st = [self.declare(f"i{x}") for x in range(k + 1)]
        for x in range(k):
            S.add(prop(st[x]), self.trans(st[x], st[x + 1]))
        S.add(Not(prop(st[k])))
        if simple:
            for a in range(k + 1):
                for b in range(a + 1, k + 1):
                    S.add(self.distintos(st[a], st[b]))
        if extra is not None:
            S.add(extra(st[0]))
        r = S.check()
        if r == unsat:
            return "valid", None
        if r == sat:
            m = S.model()
            return "cex", [self.value(m, x) for x in st]
        return "timeout", None

    def kinduction(self, prop, K, simple=False, timeout_ms=None):
        log = []
        for k in range(1, K + 1):
            kb, tr = self.bmc(lambda s: Not(prop(s)), k - 1, timeout_ms)
            if kb is not None:
                return {"result": "cex", "k": kb, "trace": tr, "log": log}
            r, cex = self.kind_step(prop, k, simple, timeout_ms=timeout_ms)
            log.append((k, r, cex))
            if r != "cex":
                return {"result": "proved" if r == "valid" else "timeout", "k": k, "log": log}
        return {"result": "unknown", "k": K, "log": log}

    def check_inductive(self, inv, prop=None, timeout_ms=None):
        """Init → Inv,  Inv ∧ T → Inv',  Inv ∧ dom → Prop."""
        prop = prop or self.safe
        s, t = self.declare("a"), self.declare("b")
        res = {}
        for name, f in [("Init → Inv", And(self.init(s), Not(inv(s)))),
                        ("Inv ∧ T → Inv'", And(inv(s), self.trans(s, t), Not(inv(t)))),
                        ("Inv → ¬Error", And(self.dom(s), inv(s), Not(prop(s))))]:
            S = self.solver(timeout_ms)
            S.add(f)
            r = S.check()
            res[name] = True if r == unsat else (False if r == sat else None)
        return res


@app.function
def sucesores_z3(M, st):
    # [LLM]
    """Todos los sucesores de st según T (enumerando modelos)."""
    s, t = M.declare("s"), M.declare("t")
    S = Solver()
    S.add(M.trans(s, t), M.concreto(s, st))
    out = set()
    while S.check() == sat:
        v = M.value(S.model(), t)
        out.add(v)
        S.add(Not(M.concreto(t, v)))
    return out


@app.function
def crosscheck(M, estados):
    # [LLM]
    """Estados en los que el SFOTS y el simulador NO tienen los mismos sucesores."""
    return [st for st in estados
            if sucesores_z3(M, st) != {x for _, _, x in sim_sucesores(M.N, st, M.rec)}]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.1 Comprobación del SFOTS frente al simulador

    Para cada estado $s$ (alcanzable o no) se enumeran **todos** los $s'$ con $\mathsf{T}(s,s')$ y se comparan
    con los sucesores del simulador. Exhaustivo para $N=2,3$ (64 y 512 estados), en las dos codificaciones y con
    y sin regeneración; aleatorio para $N=6$.
    """)
    return


@app.cell
def _():
    # [LLM]
    _rng = random.Random(0)
    _out = []
    for _modo in ("int", "bool"):
        for _rec in (False, True):
            for _N in (2, 3):
                _bad = crosscheck(AnilloSFOTS(_N, _modo, _rec), list(todos_los_estados(_N)))
                _out.append(f"* {'✅' if not _bad else '❌'} {_modo}, N={_N}, regeneración={_rec}: "
                            f"{len(_bad)} diferencias en {2 ** (3 * _N)} estados")
            _est = [tuple(tuple(_rng.randint(0, 1) for _ in range(6)) for _ in range(3)) for _ in range(100)]
            _bad = crosscheck(AnilloSFOTS(6, _modo, _rec), _est)
            _out.append(f"* {'✅' if not _bad else '❌'} {_modo}, N=6, regeneración={_rec}: "
                        f"{len(_bad)} diferencias en 100 estados aleatorios")
    mo.md("\n".join(_out))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. (2) Por qué falla la $k$-inducción del TP2

    Propiedad: $P\equiv\neg\mathsf{Error}$. La $k$-inducción (la misma función que en el TP2) comprueba el caso
    base con BMC y el **paso inductivo**: $P(s_0)\wedge\dots\wedge P(s_{k-1})\wedge\mathsf{T}\wedge\neg P(s_k)$. En el
    paso inductivo $s_0$ es un estado **cualquiera**, no necesariamente alcanzable.
    """)
    return


@app.cell
def _(N_MAIN):
    # [LLM]
    M = AnilloSFOTS(N_MAIN)
    _r = M.kinduction(M.safe, 3)
    _k1 = _r["log"][0]
    mo.vstack([
        mo.md(f"**N={N_MAIN}.** Resultado: **{_r['result']}** — "
              + "; ".join(f"k={k}: paso inductivo **{r}**" for k, r, _ in _r["log"])
              + ". El caso base (BMC) no encuentra ningún error."),
        mo.md("**Contraejemplo al paso inductivo con k=1** (W = espera, C = sección crítica, ● = testigo):\n\n"
              + tabla_traza(N_MAIN, _k1[2])),
    ])
    return (M,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.1 Los dos tipos de contraejemplo

    Forzando el primer estado del paso inductivo con una restricción adicional, Z3 da los dos tipos de
    contraejemplo posibles:

    * **dos testigos** ($\sum_i t_i\ge2$): dos procesos a la espera con testigo entran uno tras otro;
    * **sección crítica sin testigo** (exactamente un testigo, pero $c_i\wedge\neg t_i$): el dueño del testigo
      entra mientras otro sigue en la sección crítica.

    El segundo caso es importante: en ese estado hay **exactamente un testigo**, así que "siempre hay un único
    testigo" no basta para explicar por qué es inalcanzable. Hace falta también $c_i\to t_i$.
    """)
    return


@app.cell
def _(M, N_MAIN):
    # [LLM]
    _casos = [("Dos testigos", lambda s: M.num(s["t"]) >= 2),
              ("Sección crítica sin testigo (con un único testigo)",
               lambda s: And(M.un_testigo(s), Not(M.sc_con_testigo(s))))]
    _bloques = []
    for _nombre, _extra in _casos:
        _r, _cex = M.kind_step(M.safe, 1, extra=_extra)
        _s0 = M.declare("e")
        _bloques.append(mo.md(
            f"**{_nombre}** (paso inductivo con k=1: {_r})\n\n" + tabla_traza(N_MAIN, _cex) + "\n\n"
            f"En $s_0$: un testigo {'✅' if M.evaluar(M.un_testigo(_s0), _s0, _cex[0]) else '❌'}, "
            f"$c_i\\to t_i$ {'✅' if M.evaluar(M.sc_con_testigo(_s0), _s0, _cex[0]) else '❌'}, "
            f"**Inv** {'✅' if M.evaluar(M.inv(_s0), _s0, _cex[0]) else '❌'} — "
            f"alcanzable según el simulador: {'sí' if _cex[0] in explorar(N_MAIN)[0] else '**no**'}."))
    mo.vstack(_bloques)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.2 Por qué no son alcanzables: el invariante

    $$\mathsf{Inv}\equiv\Big(\textstyle\sum_i t_i=1\Big)\wedge\bigwedge_i(c_i\to t_i)$$

    * $\mathsf{Init}\Rightarrow\mathsf{Inv}$: sólo $p_0$ tiene el testigo y nadie está en la sección crítica.
    * $\mathsf{Inv}\wedge\mathsf{T}\Rightarrow\mathsf{Inv}'$: *entrar* exige el testigo; *salir* y *pasar* lo mueven de
      $i$ a $j$, y $j$ no lo tenía (había uno solo), así que sigue habiendo uno; *salir* deja $c_i=0$, y nadie más
      estaba en la sección crítica (sólo puede estar quien tiene el testigo).
    * $\mathsf{Inv}\Rightarrow\neg\mathsf{Error}$: dos procesos en la sección crítica tendrían dos testigos.

    Los dos contraejemplos violan $\mathsf{Inv}$, luego son inalcanzables. Las dos mitades son necesarias:
    "un solo testigo" no es inductivo por sí solo (desde $c_i\wedge\neg t_i$, *salir* crea un segundo testigo), y
    $c_i\to t_i$ sí es inductivo pero no excluye el error (no impide dos testigos). Reforzando la propiedad con
    $\mathsf{Inv}$, la $k$-inducción funciona con $k=1$.
    """)
    return


@app.cell
def _(M):
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    _filas = []
    for _nombre, _f in [("Inv completo", M.inv), ("sólo Σ t_i = 1", M.un_testigo), ("sólo c_i → t_i", M.sc_con_testigo)]:
        _r = M.check_inductive(_f)
        _filas.append(f"| {_nombre} | " + " | ".join(_sym[v] for v in _r.values()) + " |")
    _kr = M.kinduction(lambda s: And(M.safe(s), M.inv(s)), 3)
    mo.md("| candidato | Init → Inv | Inv ∧ T → Inv' | Inv → ¬Error |\n|---|---|---|---|\n" + "\n".join(_filas)
          + f"\n\n$k$-inducción sobre $\\neg\\mathsf{{Error}}\\wedge\\mathsf{{Inv}}$: **{_kr['result']}** con k={_kr['k']}.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.3 ¿Ayuda aumentar $k$? Con y sin caminos simples

    Un contraejemplo al paso inductivo es un camino de $k$ estados seguros que acaba en error. Sus estados están
    en la **región** de estados seguros desde los que se llega al error sin pasar por otro error. La analizamos
    con el simulador (sin Z3):

    * si la región tiene un **ciclo**, hay caminos seguros de cualquier longitud que acaban en error, y la
      $k$-inducción **sin** caminos simples falla para **todo** $k$;
    * **con** caminos simples (todos los estados distintos) acaba funcionando, pero sólo cuando $k$ supera el
      camino simple más largo de la región, que puede ser tan grande como la propia región.
    """)
    return


@app.function
def analisis_region(N):
    # [LLM]
    """Estados seguros desde los que se llega al error sin pasar por otro error (los que pueden
    aparecer en un contraejemplo del paso inductivo), cuántos son alcanzables y si hay ciclos."""
    est = list(todos_los_estados(N))
    pred = {s: [] for s in est}
    for s in est:
        for _, _, x in sim_sucesores(N, s):
            pred[x].append(s)
    B, q = set(), deque()
    for e in est:
        if sim_error(e):
            for p in pred[e]:
                if not sim_error(p) and p not in B:
                    B.add(p)
                    q.append(p)
    while q:
        x = q.popleft()
        for p in pred[x]:
            if not sim_error(p) and p not in B:
                B.add(p)
                q.append(p)
    # ciclo dentro de B (DFS iterativo con colores)
    color, ciclo = {}, False
    for r in B:
        if r in color:
            continue
        pila = [(r, iter([x for _, _, x in sim_sucesores(N, r) if x in B]))]
        color[r] = 1
        while pila and not ciclo:
            v, it = pila[-1]
            nx = next(it, None)
            if nx is None:
                color[v] = 2
                pila.pop()
            elif color.get(nx) == 1:
                ciclo = True
            elif nx not in color:
                color[nx] = 1
                pila.append((nx, iter([x for _, _, x in sim_sucesores(N, nx) if x in B])))
        if ciclo:
            break
    R, _ = explorar(N)
    return {"N": N, "estados": len(est), "alcanzables": len(R), "region": len(B),
            "region_alcanzable": len(B & R), "ciclo": ciclo}


@app.function
def kind_sweep(M, prop, kmax, simple, timeout_s=60):
    # [LLM]
    """Paso inductivo para k = 1..kmax.  Devuelve (k válido | None, k máximo probado, tiempo)."""
    t0 = time.time()
    for k in range(1, kmax + 1):
        r, _ = M.kind_step(prop, k, simple, timeout_ms=timeout_s * 1000)
        if r == "valid":
            return k, k, time.time() - t0
        if r == "timeout" or time.time() - t0 > timeout_s:
            return None, k, time.time() - t0
    return None, kmax, time.time() - t0


@app.cell
def _():
    # [LLM]
    _filas = []
    for _N in (2, 3, 4):
        _a = analisis_region(_N)
        _M = AnilloSFOTS(_N)
        _ks, _kms, _ts = kind_sweep(_M, _M.safe, 15, simple=True, timeout_s=30)
        _kn, _kmn, _tn = kind_sweep(_M, _M.safe, 15, simple=False, timeout_s=30)
        _f = lambda k, km: f"**k = {k}**" if k else f"falla hasta k = {km}"
        _filas.append(f"| {_N} | {_a['alcanzables']} | {_a['region']} | {_a['region_alcanzable']} | "
                      f"{'sí' if _a['ciclo'] else 'no'} | {_f(_kn, _kmn)} | {_f(_ks, _kms)} |")
    mo.md("| N | alcanzables | región | región ∩ alcanzables | ¿ciclo? | sin caminos simples | con caminos simples |\n"
          "|---|---|---|---|---|---|---|\n" + "\n".join(_filas) + """

    * Ningún estado de la región es alcanzable, como debe ser: el sistema es seguro.
    * Con $N=2$ no hay ciclos (pasar el testigo a quien ya lo tiene **funde** los dos testigos), y la
      $k$-inducción funciona con $k=5$ con o sin caminos simples: el camino seguro más largo de la región
      tiene 4 pasos.
    * Con $N\\ge3$ dos testigos pueden **circular** indefinidamente por el anillo sin fundirse, así que hay
      ciclos: sin caminos simples la $k$-inducción no termina nunca, y con caminos simples el $k$ necesario
      crece con el tamaño de la región (176 estados con $N=3$, 1072 con $N=4$). Por eso hacen falta PDR o
      interpolantes, que **descubren** el invariante en lugar de esperar a que $k$ sea suficientemente grande.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. (3) Seguridad con PDR e interpolantes

    Utilidades comunes: `comprobar` aplica un límite de tiempo global, `simplificar` usa la táctica
    `ctx-solver-simplify`, `tamano` cuenta las conjunciones de primer nivel y los átomos de una fórmula, y
    `interpretacion` extrae la solución de un predicado desconocido del modelo de un solver HORN (Spacer puede
    devolverla con $\exists$, que se eliminan con la táctica `qe`).
    """)
    return


@app.function
def comprobar(S, deadline, *a):
    # [LLM]
    if deadline is not None:
        rest = deadline - time.time()
        if rest <= 0:
            raise TimeoutError
        S.set("timeout", max(1, int(rest * 1000)))
    r = S.check(*a)
    if r not in (sat, unsat):
        raise TimeoutError
    return r


@app.function
def simplificar(f):
    # [LLM]
    """ctx-solver-simplify (con 'simplify' antes y después)."""
    try:
        g = Tactic("ctx-solver-simplify")(simplify(f)).as_expr()
    except Exception:
        g = f
    return simplify(g)


@app.function
def tamano(f):
    # [LLM]
    """(nº de conjunciones de primer nivel, nº de átomos)."""
    def atomos(e):
        if is_and(e) or is_or(e) or is_not(e) or is_implies(e):
            return sum(atomos(c) for c in e.children())
        if is_true(e) or is_false(e):
            return 0
        return 1
    conj = len(f.children()) if is_and(f) else (0 if is_true(f) else 1)
    return conj, atomos(f)


@app.function
def interpretacion(m, P, xs):
    # [LLM]
    """Fórmula de la solución del predicado P (del modelo m de un solver HORN) aplicada a xs.
    En la interpretación, Var(i) es el i-ésimo argumento de P."""
    fi = m[P]
    if fi is None:
        return BoolVal(True)
    f = substitute_vars(fi.else_value(), *xs)
    if tiene_cuantificador(f):                   # Spacer puede devolver ∃ en la solución
        f = Then("qe", "simplify")(f).as_expr()
    return simplify(f)


@app.function
def tiene_cuantificador(f):
    # [LLM]
    st, seen = [f], set()
    while st:
        e = st.pop()
        if e.get_id() in seen:
            continue
        seen.add(e.get_id())
        if is_quantifier(e):
            return True
        st.extend(e.children())
    return False


@app.function
def constantes(f):
    # [LLM]
    """Constantes no interpretadas (las variables de estado) de una fórmula."""
    seen, out, st = set(), set(), [f]
    while st:
        e = st.pop()
        if e.get_id() in seen:
            continue
        seen.add(e.get_id())
        if is_app(e) and e.num_args() == 0 and e.decl().kind() == Z3_OP_UNINTERPRETED:
            out.add(e)
        st.extend(e.children())
    return out


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.1 PDR

    > **Nota.** El fichero `pdr_lia.py` del repositorio LC no estaba disponible cuando se escribió este notebook,
    > así que se usa una implementación propia de PDR/IC3 con la misma interfaz que el resto ($\mathsf{Init}$,
    > $\mathsf{T}$, $\mathsf{Error}$ sobre variables enteras $0/1$). **[Sustituir por `pdr_lia.py` cuando esté disponible.]**

    * Marcos $F_0=\mathsf{Init}$, $F_1,\dots,F_k$, representados como **lemas** (cláusulas $\neg\text{cubo}$) con un
      nivel: un lema de nivel $L$ pertenece a $F_1,\dots,F_L$. Un solver incremental con literales de activación
      por nivel.
    * **Bloqueo**: mientras $F_k\wedge\mathsf{Error}$ sea satisfacible, se toma el estado malo como *obligación de
      prueba* y se intenta bloquear con la **inducción relativa** $F_{i-1}\wedge\neg c\wedge\mathsf{T}\wedge c'$. Si es
      satisfacible, el predecesor es una nueva obligación en el nivel $i-1$; si llega a $\mathsf{Init}$ hay un
      **contraejemplo real** (la cadena de obligaciones es la traza).
    * **Generalización**: el núcleo insatisfacible da un subcubo, que se reduce quitando literales mientras siga
      siendo inductivo relativo y no contenga el estado inicial.
    * **Propagación**: los lemas que siguen valiendo un nivel más arriba suben. Si un nivel queda vacío,
      $F_i=F_{i+1}$ es un **invariante inductivo**: la conjunción de los lemas de nivel $\ge i+1$.
    """)
    return


@app.class_definition
class PDR:
    # [LLM]
    """PDR / IC3 sobre el SFOTS.  Los cubos son conjunciones de literales x=0 / x=1.

    F_0 = Init;  F_i (i ≥ 1) = conjunción de los lemas de nivel ≥ i ("delta encoding").
    """

    def __init__(self, M, deadline=None, generalizar=True):
        self.M, self.deadline, self.gen = M, deadline, generalizar
        self.s, self.t = M.declare("p"), M.declare("q")
        self.xs, self.xt = M.vars(self.s), M.vars(self.t)
        self.n = len(self.xs)
        self.ini = list(sum(sim_init(M.N), ()))
        S = SolverFor("QF_LIA") if M.modo == "int" else SolverFor("QF_FD")
        S.add(M.trans(self.s, self.t))
        self.a_init, self.a_err = Bool("a_init"), Bool("a_err")
        S.add(Implies(self.a_init, M.init(self.s)), Implies(self.a_err, M.error(self.s)))
        # literales "primados" como suposiciones (para los núcleos insatisfacibles)
        self.lt = {(k, v): Bool(f"l_{k}_{v}") for k in range(self.n) for v in (0, 1)}
        for (k, v), b in self.lt.items():
            S.add(Implies(b, M.lit(self.xt[k], v)))
        self.S = S
        self.lemas = []              # [(nivel, cubo)]
        self.act = []                # act[i] activa los lemas de nivel i
        self.consultas = 0

    # ----------------------------------------------------------- auxiliares
    def cubo(self, c, xs=None):
        xs = xs or self.xs
        return And([self.M.lit(xs[k], v) for k, v in sorted(c)])

    def nuevo_nivel(self):
        self.act.append(Bool(f"act_{len(self.act)}"))

    def frame(self, i):
        return [self.a_init] if i == 0 else self.act[i:]

    def add_lema(self, c, nivel):
        self.lemas.append([nivel, c])
        self.S.add(Implies(self.act[nivel], Not(self.cubo(c))))

    def modelo(self, xs):
        m = self.S.model()
        return frozenset((k, int(self.M.value_of(m, x))) for k, x in enumerate(xs))

    def contiene_init(self, c):
        return all(self.ini[k] == v for k, v in c)

    def check(self, *a):
        self.consultas += 1
        return comprobar(self.S, self.deadline, *a)

    # ---------------------------------------------- inducción relativa
    def relativo(self, c, i):
        """F_{i-1} ∧ ¬c ∧ T ∧ c'  →  (unsat?, núcleo ⊆ c | predecesor)."""
        self.S.push()
        self.S.add(Not(self.cubo(c)))
        r = self.check(*self.frame(i - 1), *[self.lt[l] for l in c])
        if r == sat:
            p = self.modelo(self.xs)
            self.S.pop()
            return False, p
        core = {l for l in c if self.lt[l] in set(self.S.unsat_core())}
        self.S.pop()
        return True, frozenset(core)

    def generalizar(self, c, core, i):
        g = set(core) if core else set(c)
        if self.contiene_init(g):                   # tiene que excluir el estado inicial
            g.add(next(l for l in c if self.ini[l[0]] != l[1]))
        if not self.gen:
            return frozenset(g)
        for l in sorted(g):
            if l not in g or len(g) == 1:
                continue
            h = g - {l}
            if self.contiene_init(h):
                continue
            ok, core2 = self.relativo(frozenset(h), i)
            if ok:
                g = set(core2) if core2 and not self.contiene_init(core2) else h
        return frozenset(g)

    # --------------------------------------------------------- bloqueo
    def bloquear(self, c0, k):
        """Bloquea el cubo malo c0 en el nivel k.  Devuelve None o la traza de error."""
        cnt = itertools.count()
        nodos = {}
        heap = []

        def push(c, i, padre):
            idx = next(cnt)
            nodos[idx] = (c, padre)
            heapq.heappush(heap, (i, idx))
            return idx

        push(c0, k, None)
        while heap:
            i, idx = heapq.heappop(heap)
            c, padre = nodos[idx]
            if self.contiene_init(c):               # contraejemplo real
                tr, j = [], idx
                while j is not None:
                    tr.append(nodos[j][0])
                    j = nodos[j][1]
                return [self.estado(x) for x in tr]
            if i == 0:
                continue
            ok, res = self.relativo(c, i)
            if ok:
                g = self.generalizar(c, res, i)
                self.add_lema(g, i)
                if i < k:
                    push(c, i + 1, padre)
            else:
                heapq.heappush(heap, (i, idx))
                push(res, i - 1, idx)
        return None

    def estado(self, c):
        d = dict(c)
        v = [d[k] for k in range(self.n)]
        N = self.M.N
        return (tuple(v[:N]), tuple(v[N:2 * N]), tuple(v[2 * N:]))

    # ------------------------------------------------------- propagación
    def propagar(self, k):
        for i in range(1, k + 1):
            for lema in self.lemas:
                if lema[0] != i:
                    continue
                self.S.push()
                self.S.add(self.cubo(lema[1], self.xt))
                r = self.check(*self.frame(i))
                self.S.pop()
                if r == unsat:
                    lema[0] = i + 1
                    self.S.add(Implies(self.act[i + 1], Not(self.cubo(lema[1]))))
            if not any(l[0] == i for l in self.lemas):
                return i + 1
        return None

    # ------------------------------------------------------------ bucle
    def run(self):
        M = self.M
        self.nuevo_nivel()                          # act_0 (no se usa: F_0 = Init)
        if self.check(self.a_init, self.a_err) == sat:
            return {"seguro": False, "traza": [self.estado(self.modelo(self.xs))],
                    "iter": 0, "consultas": self.consultas}
        k = 1
        self.nuevo_nivel()
        while True:
            while self.check(*self.frame(k), self.a_err) == sat:
                malo = self.modelo(self.xs)
                tr = self.bloquear(malo, k)
                if tr is not None:
                    return {"seguro": False, "traza": tr, "iter": k, "consultas": self.consultas}
            self.nuevo_nivel()
            j = self.propagar(k)
            if j is not None:
                cubos = [c for nivel, c in self.lemas if nivel >= j]
                g = M.declare("g")
                inv = And([Not(self.cubo(c, M.vars(g))) for c in cubos]) if cubos else simplify(And())
                return {"seguro": True, "inv": inv, "lemas": len(cubos), "iter": k,
                        "consultas": self.consultas}
            k += 1


@app.function
def pdr(M, timeout_s=None, generalizar=True):
    # [LLM]
    dl = None if timeout_s is None else time.time() + timeout_s
    return PDR(M, dl, generalizar).run()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.2 Interpolantes calculados con CHCs

    **Algoritmo de interpolantes e invariantes** (McMillan). Para $k=1,2,\dots$, empezando con $R=\mathsf{Init}$:

    $$A\equiv R(s_0)\wedge\mathsf{T}(s_0,s_1)\qquad B\equiv\mathsf{T}(s_1,s_2)\wedge\dots\wedge\mathsf{T}(s_{k-1},s_k)\wedge\textstyle\bigvee_{j=1}^k\mathsf{Error}(s_j)$$

    * $A\wedge B$ satisfacible: si $R=\mathsf{Init}$ es un **contraejemplo real**; si no, la sobreaproximación es
      demasiado grosera y se aumenta $k$.
    * $A\wedge B$ insatisfacible: el interpolante $I(s_1)$ sobreaproxima los sucesores de $R$ y no llega al error en
      $k-1$ pasos. Si $I\Rightarrow R$ hay **punto fijo** y $R$ es un invariante inductivo; si no, $R:=R\vee I$.

    **Interpolante como CHC.** Z3 ya no calcula interpolantes de Craig directamente; se plantean como un
    predicado desconocido $\mathsf{Itp}(s_1)$:

    $$\forall.\ A\to\mathsf{Itp}(s_1)\qquad\qquad\forall.\ \mathsf{Itp}(s_1)\wedge B\to\bot$$

    Cualquier solución es un interpolante ($A\Rightarrow\mathsf{Itp}$, $\mathsf{Itp}\wedge B$ insatisfacible, y sólo
    habla de $s_1$). Se resuelve con Spacer **sin *inlining***: con él, Spacer sustituye $\mathsf{Itp}$ por la
    imagen exacta de $A$ (un interpolante enorme y con $\exists$); sin él, devuelve los lemas que bloquean $B$,
    que son pequeños.
    """)
    return


@app.function
def interpolante_chc(M, A, B, s1, deadline=None):
    # [LLM]
    """Interpolante de A(.., s1) y B(s1, ..) como solución del predicado desconocido Itp(s1):
         A → Itp(s1)          Itp(s1) ∧ B → False
    Devuelve la fórmula sobre las variables de s1 o None si A ∧ B es satisfacible."""
    xs = M.vars(s1)
    Itp = Function("Itp", *[M.sort()] * len(xs), BoolSort())
    vA = sorted(constantes(A) | set(xs), key=str)
    vB = sorted(constantes(B) | set(xs), key=str)
    S = SolverFor("HORN")
    S.set("fp.engine", "spacer")
    # sin "inlining", Spacer no sustituye Itp por la imagen exacta de A y devuelve
    # un interpolante a partir de los lemas que bloquean B (pequeño y sin cuantificadores)
    S.set("fp.xform.inline_eager", False)
    S.set("fp.xform.inline_linear", False)
    S.add(ForAll(vA, Implies(A, Itp(*xs))))
    S.add(ForAll(vB, Implies(And(Itp(*xs), B), False)))
    r = comprobar(S, deadline)
    if r == unsat:
        return None
    return interpretacion(S.model(), Itp, xs)


@app.function
def interpolantes(M, timeout_s=None):
    # [LLM]
    """Algoritmo de McMillan (interpolantes e invariantes) con interpolantes vía CHCs.

    Para k = 1, 2, …:  R := Init
        A ≡ R(s0) ∧ T(s0,s1)        B ≡ T(s1,s2) ∧ … ∧ T(s_{k-1},s_k) ∧ (Err(s1) ∨ … ∨ Err(s_k))
        A ∧ B sat:  si R = Init → contraejemplo real;  si no → k := k+1 (aproximación demasiado grosera)
        A ∧ B unsat: I := Itp(A,B);  si I ⇒ R → R es un invariante inductivo;  si no R := R ∨ I
    """
    dl = None if timeout_s is None else time.time() + timeout_s
    g = M.declare("g")
    s0 = M.declare(0)
    S = M.solver()
    S.add(M.init(s0), M.error(s0))
    if comprobar(S, dl) == sat:
        return {"seguro": False, "traza": [M.value(S.model(), s0)], "iter": 0, "k": 0}
    n_itp, k = 0, 1
    while True:
        st = [M.declare(x) for x in range(k + 1)]
        R = [M.init(g)]                                   # disyuntos de R (sobre g)
        while True:
            Rs0 = substitute(Or(R), list(zip(M.vars(g), M.vars(st[0]))))
            A = And(Rs0, M.trans(st[0], st[1]))
            B = And(*[M.trans(st[x], st[x + 1]) for x in range(1, k)],
                    Or([M.error(st[x]) for x in range(1, k + 1)]))
            I = interpolante_chc(M, A, B, st[1], dl)
            if I is None:
                if len(R) == 1:                           # desde Init: error real
                    Sb = M.solver()
                    Sb.add(A, B)
                    comprobar(Sb, dl)
                    m = Sb.model()
                    tr = [M.value(m, x) for x in st]
                    j = next(x for x in range(1, k + 1) if is_true(m.eval(M.error(st[x]), True)))
                    return {"seguro": False, "traza": tr[:j + 1], "iter": n_itp, "k": k}
                k += 1
                break
            n_itp += 1
            Ig = substitute(I, list(zip(M.vars(st[1]), M.vars(g))))
            Sc = M.solver()
            Sc.add(M.dom(g), Ig, Not(Or(R)))
            if comprobar(Sc, dl) == unsat:                  # I ⇒ R: punto fijo
                return {"seguro": True, "inv": simplify(Or(R)), "iter": n_itp, "k": k}
            R.append(Ig)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.3 Spacer (para la comparación del apartado 5)

    El problema completo como CHCs con un predicado desconocido $\mathsf{Inv}$:
    $\mathsf{Init}\to\mathsf{Inv}$, $\ \mathsf{Inv}\wedge\mathsf{T}\to\mathsf{Inv}'$, $\ \mathsf{Inv}\wedge\mathsf{Error}\to\bot$.
    `sat` significa seguro (la solución de $\mathsf{Inv}$ es el invariante) y `unsat` inseguro.
    """)
    return


@app.function
def spacer(M, timeout_s=None):
    # [LLM]
    """CHCs: Init → Inv,  Inv ∧ T → Inv',  Inv ∧ Err → False;  resueltas con Spacer."""
    dl = None if timeout_s is None else time.time() + timeout_s
    s, t = M.declare("x"), M.declare("y")
    xs, xt = M.vars(s), M.vars(t)
    Inv = Function("Inv", *[M.sort()] * len(xs), BoolSort())
    S = SolverFor("HORN")
    S.set("fp.engine", "spacer")
    S.add(ForAll(xs, Implies(M.init(s), Inv(*xs))))
    S.add(ForAll(xs + xt, Implies(And(Inv(*xs), M.trans(s, t)), Inv(*xt))))
    S.add(ForAll(xs, Implies(And(Inv(*xs), M.error(s)), False)))
    r = comprobar(S, dl)
    stats = {k: v for k, v in S.statistics()}
    prof = stats.get("SPACER max depth", stats.get("spacer max depth"))
    if r == sat:
        g = M.declare("g")
        inv = interpretacion(S.model(), Inv, M.vars(g))
        return {"seguro": True, "inv": inv, "iter": prof, "stats": stats}
    return {"seguro": False, "iter": prof, "stats": stats}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.4 Extracción y verificación independiente de los invariantes

    `verificar_invariante` usa un `Solver()` nuevo, sin nada en común con los algoritmos, para comprobar
    $\mathsf{Init}\Rightarrow\mathsf{Inv}$, $\ \mathsf{Inv}\wedge\mathsf{T}\Rightarrow\mathsf{Inv}'$ y
    $\mathsf{Inv}\Rightarrow\neg\mathsf{Error}$. Además comparamos cada invariante con el esperado en los dos sentidos
    y contamos (con el simulador) cuántos de los $2^{3N}$ estados lo satisfacen: un invariante inductivo tiene que
    contener todos los alcanzables, y cuanto más cerca esté de ellos, más preciso es.
    """)
    return


@app.function
def sobre(M, inv):
    # [LLM]
    """Convierte un invariante sobre las variables genéricas 'g' en una función s ↦ Inv(s)."""
    g = M.declare("g")
    return lambda s: substitute(inv, list(zip(M.vars(g), M.vars(s))))


@app.function
def verificar_invariante(M, inv):
    # [LLM]
    """Verificación independiente (Solver nuevo):  Init → Inv,  Inv ∧ T → Inv',  Inv → ¬Error."""
    return M.check_inductive(sobre(M, inv))


@app.function
def comparar(M, inv):
    # [LLM]
    """(Inv_encontrado ⇒ Inv_esperado, Inv_esperado ⇒ Inv_encontrado), dentro del dominio 0/1."""
    g = M.declare("g")
    f = sobre(M, inv)(g)
    res = []
    for a, b in [(f, M.inv(g)), (M.inv(g), f)]:
        S = Solver()
        S.add(M.dom(g), a, Not(b))
        res.append(S.check() == unsat)
    return tuple(res)


@app.function
def contar_estados(M, inv):
    # [LLM]
    """Nº de estados (de los 2^(3N)) que satisfacen el invariante; sólo para N pequeño."""
    g = M.declare("g")
    f = sobre(M, inv)(g)
    return sum(M.evaluar(f, g, st) for st in todos_los_estados(M.N))


@app.function
def legible(f, top=True):
    # [LLM]
    """Fórmula legible: x en vez de x == 1, ¬x en vez de x == 0, sin el sufijo _g."""
    def atomo(e):
        """Átomo sobre una variable 0/1  →  'x' o '¬x' (si se puede)."""
        def nombre(x):
            return str(x).replace("_g", "")
        if is_const(e) and is_bool(e) and not is_true(e) and not is_false(e):
            return nombre(e)
        if is_eq(e) and is_bool(e.arg(0)):                       # equivalencia entre fórmulas
            return "(" + legible(e.arg(0), False) + " ↔ " + legible(e.arg(1), False) + ")"
        if is_app(e) and e.num_args() == 2:
            a, b = e.arg(0), e.arg(1)
            if is_int_value(a) and is_const(b):
                a, b = b, a
                flip = {is_le: is_ge, is_ge: is_le, is_lt: is_gt, is_gt: is_lt}
            else:
                flip = None
            if is_const(a) and is_int_value(b):
                v = b.as_long()
                tests = [(is_eq, {1: True, 0: False}), (is_ge, {1: True}), (is_gt, {0: True}),
                         (is_le, {0: False}), (is_lt, {1: False})]
                for test, tabla in tests:
                    if flip:
                        test = flip.get(test, test)
                    if test(e) and v in tabla:
                        return nombre(a) if tabla[v] else "¬" + nombre(a)
        return str(e).replace("_g", "")

    if is_and(f):
        partes = [legible(c, False) for c in f.children()]
        return ("\n∧ " if top else " ∧ ").join(partes) if top else "(" + " ∧ ".join(partes) + ")"
    if is_or(f):
        partes = [legible(c, False) for c in f.children()]
        return ("\n∨ " if top else " ∨ ").join(partes) if top else "(" + " ∨ ".join(partes) + ")"
    if is_not(f):
        a = legible(f.arg(0), False)
        return a[1:] if a.startswith("¬") else "¬" + a
    if is_implies(f):
        return "(" + legible(f.arg(0), False) + " → " + legible(f.arg(1), False) + ")"
    return atomo(f)


@app.cell
def _(N_MAIN, TIMEOUT_S):
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    M3 = AnilloSFOTS(N_MAIN, "int")
    res3 = {}
    for _nombre, _alg in [("PDR", pdr), ("Interpolantes", interpolantes), ("Spacer", spacer)]:
        _t = time.time()
        _r = _alg(M3, TIMEOUT_S)
        _r["tiempo"] = time.time() - _t
        _r["inv_s"] = simplificar(_r["inv"])
        res3[_nombre] = _r
    _g = M3.declare("g")
    _nalc = len(explorar(N_MAIN)[0])
    _nesp = contar_estados(M3, M3.inv(_g))
    _filas = []
    for _nombre, _r in res3.items():
        _v = verificar_invariante(M3, _r["inv"])
        _c = comparar(M3, _r["inv"])
        _filas.append(f"| {_nombre} | {_r['tiempo']:.2f} | {_r['iter']} | {tamano(_r['inv_s'])[0]} | {tamano(_r['inv_s'])[1]} | "
                      + " ".join(_sym[x] for x in _v.values())
                      + f" | {_sym[_c[0]]} | {_sym[_c[1]]} | {contar_estados(M3, _r['inv'])} |")
    mo.md(f"**N={N_MAIN}** (codificación `Int`). Hay {_nalc} estados alcanzables; el invariante esperado tiene {_nesp}.\n\n"
          "| algoritmo | tiempo (s) | iteraciones | conjunciones | átomos | verificación independiente | Inv ⇒ esperado | esperado ⇒ Inv | estados que lo cumplen |\n"
          "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(_filas))
    return M3, res3


@app.cell
def _(res3):
    # [LLM]
    mo.vstack([mo.md(f"**{_n}** ({tamano(_r['inv_s'])[1]} átomos):\n\n```\n{legible(_r['inv_s'])}\n```")
               for _n, _r in res3.items()])
    return


@app.cell
def _(M3, res3):
    # [LLM] comparación de los invariantes entre sí
    _nombres = list(res3)
    _g = M3.declare("g")
    def _equiv(a, b):
        _S = Solver()
        _S.add(M3.dom(_g), sobre(M3, a)(_g) != sobre(M3, b)(_g))
        return _S.check() == unsat
    _filas = [f"| {a} | " + " | ".join("≡" if _equiv(res3[a]["inv"], res3[b]["inv"]) else "≢" for b in _nombres) + " |"
              for a in _nombres]
    mo.md("**¿Son equivalentes entre sí?**\n\n| | " + " | ".join(_nombres) + " |\n|---|" + "---|" * len(_nombres) + "\n"
          + "\n".join(_filas))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Lectura de los invariantes.** Un invariante inductivo sólo tiene que **contener los alcanzables** y
    **excluir el error**; hay muchos, y cada algoritmo encuentra uno distinto, en general diferente del que
    escribiríamos a mano:

    * **Spacer** (y, con este modelo, también el algoritmo de **interpolantes**, que usa Spacer para cada
      interpolante) da exclusiones por pares: $\neg(t_i\wedge t_j)$ (a lo sumo un testigo), $\neg(c_i\wedge c_j)$ y
      $\neg(c_i\wedge t_j)$ para $i\neq j$ (si alguien está en la sección crítica, nadie más tiene el testigo). Es
      **más débil** que el esperado: no exige que haya **algún** testigo ni que quien está en la sección crítica lo
      tenga, porque para la seguridad no hace falta.
    * **PDR** da lemas del mismo tipo ($\neg(t_i\wedge t_j)$, $\neg(c_i\wedge\neg t_i)$, …) y a veces hechos extra
      que también son ciertos en los alcanzables, como $\neg(w_i\wedge c_i)$ o "hay algún testigo". El conjunto
      exacto de lemas **varía entre ejecuciones**, porque depende de los modelos que devuelve Z3 en cada consulta:
      la tabla de arriba es la de esta ejecución.
    * El de interpolantes es una **disyunción** $R=\mathsf{Init}\vee I_1\vee I_2\vee\dots$, por eso es el más grande
      aunque describa los mismos estados.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. (4) La variante insegura: regeneración del testigo

    Se añade la regla $\textsf{regenerar}: w_i\wedge\neg t_i\to t_i'=1$ (parámetro `recuperacion=True`). Ahora puede
    haber dos testigos, que es precisamente el tipo de estado del contraejemplo del apartado 2.

    **Traza mínima con BMC.** Cada proceso necesita al menos dos pasos para llegar a la sección crítica (pedir y
    entrar) y hace falta una regeneración: **5 pasos**, sea cual sea $N$. El BMC aumenta $k$ desde 0, así que la
    primera traza que encuentra es mínima (UNSAT para $k<5$).
    """)
    return


@app.cell
def _(N_MAIN):
    # [LLM]
    _filas = []
    for _N in range(2, 9):
        _M = AnilloSFOTS(_N, "int", True)
        _t = time.time()
        _k, _tr = _M.bmc(_M.error, 10)
        _ok, _, _ = reproducir(_N, _tr, True)
        _filas.append(f"| {_N} | {_k} | {'✅' if _ok and sim_error(_tr[-1]) else '❌'} | {time.time() - _t:.2f} |")
    MR = AnilloSFOTS(N_MAIN, "int", True)
    _k, traza_bmc = MR.bmc(MR.error, 10)
    mo.vstack([
        mo.md("| N | longitud mínima (BMC) | validada por el simulador | tiempo (s) |\n|---|---|---|---|\n"
              + "\n".join(_filas)),
        mo.md(f"**Traza de error obtenida con BMC (N={N_MAIN})**\n\n" + tabla_traza(N_MAIN, traza_bmc, True)),
    ])
    return MR, traza_bmc


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    En el paso de **regenerar** el número de testigos pasa de 1 a 2: el sistema alcanza ahora el tipo de estado
    que en el apartado 2 era el contraejemplo inalcanzable de la $k$-inducción.

    **Detección con los dos algoritmos (y Spacer).** PDR devuelve la cadena de obligaciones de prueba desde el
    estado inicial; el algoritmo de interpolantes, el modelo de $A\wedge B$ con $R=\mathsf{Init}$; Spacer sólo el
    veredicto (`unsat`). Cada traza se valida con el simulador.
    """)
    return


@app.cell
def _(MR, N_MAIN, TIMEOUT_S):
    # [LLM]
    _filas = []
    for _N in (2, N_MAIN, 5):
        _M = AnilloSFOTS(_N, "int", True)
        for _nombre, _alg in [("PDR", pdr), ("Interpolantes", interpolantes), ("Spacer", spacer)]:
            _t = time.time()
            _r = _alg(_M, TIMEOUT_S)
            _dt = time.time() - _t
            _tr = _r.get("traza")
            _val = (("✅" if reproducir(_N, _tr, True)[0] and sim_error(_tr[-1]) else "❌") if _tr else "—")
            _filas.append(f"| {_N} | {_nombre} | {'**inseguro**' if not _r['seguro'] else 'seguro'} | "
                          f"{len(_tr) - 1 if _tr else '—'} | {_val} | {_dt:.2f} |")
    _rp = pdr(MR, TIMEOUT_S)
    mo.vstack([
        mo.md("| N | algoritmo | veredicto | longitud de la traza | validada | tiempo (s) |\n|---|---|---|---|---|---|\n"
              + "\n".join(_filas)),
        mo.md(f"**Traza encontrada por PDR (N={N_MAIN})** — no tiene por qué ser mínima:\n\n" + tabla_traza(N_MAIN, _rp["traza"], True)),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. (5) Comparación para $N$ creciente

    Para cada $N$ y cada algoritmo (codificación `Int`, límite de 120 s): **tiempo** de reloj, **iteraciones** y
    **tamaño** del invariante (conjunciones de primer nivel y átomos, tras `ctx-solver-simplify`). Las iteraciones
    no significan lo mismo en los tres:

    | | iteraciones |
    |---|---|
    | PDR | nº de marcos $k$ hasta que dos consecutivos coinciden |
    | Interpolantes | nº de interpolantes calculados (en todas las profundidades) |
    | Spacer | profundidad máxima (`SPACER max depth` de las estadísticas de Z3) |

    Cada invariante obtenido pasa también por `verificar_invariante` (columna *verificado*). La tabla se lee de
    `bench_ex1.json` si existe; el botón la vuelve a calcular (varios minutos).
    """)
    return


@app.function
def run_benchmark(Ns=(2, 3, 4, 5, 6, 7, 8, 10, 12), timeout_s=120, modos=("int",)):
    # [LLM]
    algoritmos = {"PDR": pdr, "Interpolantes": interpolantes, "Spacer": spacer}
    rows = []
    for N in Ns:
        for modo in modos:
            for nombre, alg in algoritmos.items():
                M = AnilloSFOTS(N, modo)
                t = time.time()
                row = {"N": N, "modo": modo, "algoritmo": nombre}
                try:
                    r = alg(M, timeout_s)
                    row["tiempo"] = round(time.time() - t, 3)
                    row["iter"] = r["iter"]
                    inv = simplificar(r["inv"])
                    row["conj"], row["atomos"] = tamano(inv)
                    row["verificado"] = all(v is True for v in verificar_invariante(M, r["inv"]).values())
                except TimeoutError:
                    row["tiempo"] = None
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
    _path = (mo.notebook_dir() or Path(".")) / "bench_ex1.json"
    if bench_btn.value:
        bench = run_benchmark()
        _path.write_text(json.dumps(bench, indent=1, ensure_ascii=False))
    elif _path.exists():
        bench = json.loads(_path.read_text())
    else:
        bench = None
    if bench:
        _f = lambda r, k: "⏱" if r.get("tiempo") is None else r.get(k)
        _tbl = mo.md("| N | algoritmo | tiempo (s) | iteraciones | conjunciones | átomos | verificado |\n"
                     "|---|---|---|---|---|---|---|\n"
                     + "\n".join(f"| {r['N']} | {r['algoritmo']} | {_f(r, 'tiempo')} | {_f(r, 'iter')} | "
                                  f"{_f(r, 'conj')} | {_f(r, 'atomos')} | "
                                  f"{'—' if r.get('tiempo') is None else ('✅' if r.get('verificado') else '❌')} |"
                                  for r in bench))
    else:
        _tbl = mo.md("*(sin resultados: pulsa el botón)*")
    _tbl
    return (bench,)


@app.cell
def _(bench):
    # [LLM] gráficas
    mo.stop(not bench)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 4))
    for _alg, _m in [("PDR", "o"), ("Interpolantes", "s"), ("Spacer", "^")]:
        _pts = [(r["N"], r["tiempo"], r.get("atomos")) for r in bench if r["algoritmo"] == _alg and r.get("tiempo") is not None]
        if _pts:
            _a1.plot([p[0] for p in _pts], [p[1] for p in _pts], marker=_m, label=_alg)
            _a2.plot([p[0] for p in _pts], [p[2] for p in _pts], marker=_m, label=_alg)
    _a1.set_yscale("log"); _a1.set_xlabel("N"); _a1.set_ylabel("tiempo (s, escala log)"); _a1.set_title("Tiempo")
    _a2.set_yscale("log"); _a2.set_xlabel("N"); _a2.set_ylabel("átomos (escala log)"); _a2.set_title("Tamaño del invariante")
    for _a in (_a1, _a2):
        _a.grid(alpha=0.3); _a.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Análisis** (resultados de `bench_ex1.json`).

    * **Tiempo.** PDR y Spacer van **a la par** (los dos son el mismo esquema IC3: marcos, obligaciones de prueba,
      generalización y propagación) y llegan a $N=12$ en menos de un minuto. Que nuestro PDR en Python compita con
      Spacer (C++) se explica porque el modelo es proposicional y casi todo el tiempo se pasa dentro de Z3. El
      algoritmo de **interpolantes** es unas 3 veces más lento y no termina con $N=12$ en 120 s: cada iteración
      resuelve un CHC sobre un desenrollado de $k$ pasos, y cuando la sobreaproximación es demasiado grosera tiene
      que volver a empezar con $k$ mayor.
    * **Iteraciones.** Crecen lentamente con $N$ en los tres (de unas 5 a unas 14): el número de marcos o de
      interpolantes necesarios depende de la longitud de los caminos hasta el error, no del número de estados.
    * **Tamaño.** El invariante de Spacer tiene **exactamente** $4\binom{N}{2}=2N(N-1)$ cláusulas binarias
      ($\neg(t_i\wedge t_j)$, $\neg(c_i\wedge c_j)$, $\neg(c_i\wedge t_j)$, $\neg(c_j\wedge t_i)$ para cada par): crece de
      forma **cuadrática**. El de PDR también es cuadrático pero algo menor a partir de $N\approx6$ (usa
      $\neg(c_i\wedge\neg t_i)$, que cubre con un solo lema lo que Spacer expresa con $N-1$). El de interpolantes es,
      con diferencia, el más grande (miles de átomos), porque es una disyunción de interpolantes.
    * **Codificación.** El invariante "natural" en LIA, $\sum_i t_i=1\wedge\bigwedge_i c_i\le t_i$, tiene **tamaño
      lineal**, pero ninguno de los tres algoritmos lo descubre: todos generalizan a partir de cubos de literales
      y acaban en exclusiones por pares. Escribirlo a mano y comprobarlo (sección 5.2) es instantáneo para
      cualquier $N$.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 9. Conclusiones

    | Apartado | Resultado | Método |
    |---|---|---|
    | (1) SFOTS | $3N$ variables, $4N$ reglas, `Int` 0/1 o `Bool` | comprobado con el simulador (exhaustivo con $N=2,3$) |
    | (2) $k$-inducción | falla con $k$ pequeño; contraejemplos con **dos testigos** o **sección crítica sin testigo** | inalcanzables porque $\mathsf{Inv}\equiv\sum t_i=1\wedge\bigwedge(c_i\to t_i)$ es inductivo; con $N\ge3$ sin caminos simples falla para todo $k$ |
    | (3) seguridad | **seguro**; invariantes de PDR, interpolantes y Spacer verificados de forma independiente | PDR, interpolantes vía CHC y Spacer; invariantes distintos del esperado (en general más débiles) pero todos válidos |
    | (4) regeneración | **inseguro**; traza mínima de **5 pasos** para todo $N$ | BMC; detectado por PDR, interpolantes y Spacer; trazas validadas con el simulador |
    | (5) comparación | PDR ≈ Spacer, interpolantes ≈ 3× más lento (sin terminar con $N=12$); invariantes de tamaño cuadrático (Spacer: $2N(N-1)$ cláusulas) | benchmark con $N$ hasta 12, todos los invariantes verificados |

    * La $k$-inducción falla porque la propiedad no es inductiva: los contraejemplos parten de estados
      inalcanzables, y con $N\ge3$ esos estados forman ciclos, así que aumentar $k$ no basta.
    * PDR e interpolantes **construyen** el invariante que falta; no tiene por qué ser el que escribiríamos a mano,
      sólo tiene que contener los alcanzables y excluir el error.
    * La regeneración local del testigo rompe la exclusión mutua en sólo 5 pasos.
    """)
    return


if __name__ == "__main__":
    app.run()
