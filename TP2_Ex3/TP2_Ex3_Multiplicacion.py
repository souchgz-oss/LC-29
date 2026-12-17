import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    # [LLM] Código generado con Claude (Anthropic, Claude Opus 5.5) — ver nota sobre LLM.
    import json
    import random
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    from z3 import (And, BitVec, BitVecVal, BVAddNoOverflow, Const, EnumSort, Extract,
                    ForAll, If, Implies, Int, LShR, Not, Or, Solver, ULT, ZeroExt,
                    is_true, sat, simplify, substitute, unsat)

    # [LLM] nodos del CFA
    Node, (INIT, SKIP, LEFT, RIGHT, STOP, ERROR) = EnumSort(
        "Node", ["init", "skip", "left", "right", "stop", "error"])
    NODE = {"init": INIT, "skip": SKIP, "left": LEFT, "right": RIGHT, "stop": STOP, "error": ERROR}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TP2 · Ejercicio 3 — Multiplicación de enteros: SFOTS, $k$-inducción y terminación

    **Lógica Computacional 2026-2027** · Grupo G29

    > **Uso de LLM.** Todo el código Python de este notebook fue generado por
    > **Claude (Anthropic, modelo Claude Opus 5.5)** a partir de las decisiones de
    > modelado tomadas por el grupo (sección 2) y fue probado por el grupo. Las celdas
    > generadas están marcadas con el comentario `# [LLM]`.
    > Diálogo completo con el LLM: **https://claude.ai/share/2574b2b5-2c0f-4242-b58d-9ac5c91f72c3**.

    ## 1. El problema

    El programa imperativo

    ```python
    assert a >= 0 and b >= 0
    x, y, z = a, b, 0
    while not y == 0:
        if even(y): x, y, z = x << 1, y >> 1, z
        else:       x, y, z = x, y - 1, z + x
    # al final debe ser z == a*b
    ```

    calcula $a\cdot b$ con precisión de $n$ bits. El documento *Multiplicação de Inteiros* lo modela con
    el siguiente *Control Flow Automaton* (CFA), que hace explícitos los dos posibles **overflows**
    (en $2x$ y en $z+x$):
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph TD
      init["init<br/>x,y,z ← a,b,0"] --> skip
      skip -- "y ≠ 0 ∧ even(y)" --> left["left<br/>x,y,z ← 2x, y/2, z"]
      skip -- "y ≠ 0 ∧ odd(y)" --> right["right<br/>x,y,z ← x, y−1, z+x"]
      skip -- "y = 0" --> stop
      left -- "sin overflow" --> skip
      right -- "sin overflow" --> skip
      left -- overflow --> error1["error"]
      right -- overflow --> error2["error"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Se pide:

    * **(a)** un SFOTS con `BitVec` de $n$ bits que describa el CFA (variables, estado inicial, transición y error);
    * **(b)** verificar con $k$-inducción si $x\cdot y+z=a\cdot b$ es un invariante;
    * **(c)** con la precondición $a<2^{n/2}\wedge b<2^{n/2}$, probar con $k$-inducción que el error es inalcanzable;
    * **(d)** codificar la propiedad de animación "el programa termina para cualesquiera $a,b$" y probarla.

    ## 2. Decisiones de modelado

    **Estado.** $(pc, a, b, x, y, z)$: $pc$ es uno de los 6 nodos (un `EnumSort` de Z3) y $a,b,x,y,z$ son
    `BitVec` de $n$ bits **sin signo** ($n$ par). $a$ y $b$ son constantes de la ejecución ($a'=a$, $b'=b$),
    pero son variables del estado porque aparecen en las propiedades.

    **Semántica de los nodos.** El estado es el nodo y el valor de las variables a la **entrada** del nodo.
    Al salir se ejecuta la acción y su resultado viaja por la ligación cuya condición se cumple. En
    particular, la ligación a `error` lleva el **resultado ya desbordado** (el *output* del nodo), como
    dice el documento.

    **Overflow.** `BitVec` trabaja módulo $2^n$ y nunca señala errores, así que el desbordamiento se
    detecta a mano: $2x = x+x$ desborda sse `¬BVAddNoOverflow(x, x, False)`, y $z+x$ desborda sse
    `¬BVAddNoOverflow(z, x, False)`. Las dos ligaciones de `left` (y de `right`) se distinguen por esa
    condición, lo que codifica la **prioridad** de la ligación de error. $y/2$ es `LShR(y, 1)`, la paridad
    es el bit menos significativo y $y-1$ no puede desbordar porque en `right` siempre $y\neq0$.

    **Nodos terminales.** `stop` y `error` repiten el estado (auto-lazo), para que toda traza sea infinita.

    **Estado inicial.** $pc=\mathsf{init}$ con $a,b$ libres; $x,y,z$ también libres (los asigna `init`).

    **Herramientas.** BMC, $k$-inducción e invariantes inductivos en Z3, y un **simulador en Python**
    (enteros normales) para comprobar que el SFOTS hace exactamente lo mismo que el programa.
    """)
    return


@app.cell
def _():
    # [LLM] Parámetros
    N_BITS = 8         # tamaño principal de los BitVec
    N_SMALL = 6        # tamaño para las pruebas BitVec con multiplicaciones exactas (ver sección 7)
    TIMEOUT_MS = 120_000
    return N_BITS, N_SMALL, TIMEOUT_MS


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Simulador (modelo de referencia)

    Ejecuta el CFA con enteros de Python, que no tienen límite de tamaño, y detecta el overflow comparando
    el resultado con $2^n$. Devuelve la secuencia de estados $(pc,x,y,z)$ hasta el primer nodo terminal.
    """)
    return


@app.function
def simulate(a, b, n, max_steps=1_000_000):
    # [LLM]
    """Ejecuta el CFA con enteros de Python; estados (pc, x, y, z) desde init
    hasta el primer nodo terminal (incluido)."""
    M = 1 << n
    pc, x, y, z = "init", None, None, None
    tr = [(pc, x, y, z)]
    while pc not in ("stop", "error"):
        if pc == "init":
            pc, x, y, z = "skip", a, b, 0
        elif pc == "skip":
            pc = "stop" if y == 0 else ("left" if y % 2 == 0 else "right")
        elif pc == "left":
            r = 2 * x
            pc, x, y = ("error" if r >= M else "skip"), r % M, y // 2
        elif pc == "right":
            r = z + x
            pc, y, z = ("error" if r >= M else "skip"), y - 1, r % M
        tr.append((pc, x, y, z))
        if len(tr) > max_steps:
            raise RuntimeError("no termina")
    return tr


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. (a) El SFOTS en Z3

    Con $\mathsf{keep}\equiv x'=x\wedge y'=y\wedge z'=z$, $\mathsf{ovf}_L\equiv\neg\mathtt{BVAddNoOverflow}(x,x)$ y
    $\mathsf{ovf}_R\equiv\neg\mathtt{BVAddNoOverflow}(z,x)$:

    $$
    \mathsf{T}(s,s')\equiv a'=a\wedge b'=b\wedge\left\{\begin{array}{ll}
    pc=\mathsf{init}\wedge pc'=\mathsf{skip}\wedge x'=a\wedge y'=b\wedge z'=0 & \vee\\
    pc=\mathsf{skip}\wedge y=0\wedge pc'=\mathsf{stop}\wedge\mathsf{keep} & \vee\\
    pc=\mathsf{skip}\wedge y\neq0\wedge \mathrm{even}(y)\wedge pc'=\mathsf{left}\wedge\mathsf{keep} & \vee\\
    pc=\mathsf{skip}\wedge y\neq0\wedge \mathrm{odd}(y)\wedge pc'=\mathsf{right}\wedge\mathsf{keep} & \vee\\
    pc=\mathsf{left}\wedge pc'=(\mathsf{ovf}_L\,?\,\mathsf{error}:\mathsf{skip})\wedge x'=x+x\wedge y'=y\gg1\wedge z'=z & \vee\\
    pc=\mathsf{right}\wedge pc'=(\mathsf{ovf}_R\,?\,\mathsf{error}:\mathsf{skip})\wedge x'=x\wedge y'=y-1\wedge z'=z+x & \vee\\
    pc\in\{\mathsf{stop},\mathsf{error}\}\wedge pc'=pc\wedge\mathsf{keep}
    \end{array}\right.
    $$

    $\mathsf{Init}(s)\equiv pc=\mathsf{init}$ (más una precondición sobre $a,b$ cuando se pida) y
    $\mathsf{Error}(s)\equiv pc=\mathsf{error}$.

    Para las propiedades con la **cuenta exacta** usamos $\overline{v}=\mathtt{ZeroExt}(n,v)$ (el valor en
    $2n$ bits): el producto de dos valores de $n$ bits nunca desborda en $2n$ bits.
    """)
    return


@app.class_definition
class MultSFOTS:
    # [LLM]
    """SFOTS del CFA de la multiplicación, con BitVec de n bits sin signo."""

    def __init__(self, n):
        assert n % 2 == 0
        self.n = n

    def declare(self, k):
        return {"pc": Const(f"pc_{k}", Node), **{v: BitVec(f"{v}_{k}", self.n) for v in "abxyz"}}

    # --------------------------------------------------------- auxiliares
    def even(self, v):
        return Extract(0, 0, v) == 0

    def E(self, v):
        """Valor exacto en 2n bits."""
        return ZeroExt(self.n, v)

    def zero(self):
        return BitVecVal(0, self.n)

    def ovf_left(self, s):
        return Not(BVAddNoOverflow(s["x"], s["x"], False))

    def ovf_right(self, s):
        return Not(BVAddNoOverflow(s["z"], s["x"], False))

    # ------------------------------------------------------- componentes
    def init(self, s, pre=None):
        f = s["pc"] == INIT
        return f if pre is None else And(f, pre(s))

    def pre_half(self, s):
        """a < 2^(n/2) ∧ b < 2^(n/2)"""
        h = BitVecVal(1 << (self.n // 2), self.n)
        return And(ULT(s["a"], h), ULT(s["b"], h))

    def pre_prod(self, s):
        """a·b < 2^n (cuenta exacta)"""
        return ULT(self.E(s["a"]) * self.E(s["b"]), BitVecVal(1 << self.n, 2 * self.n))

    def trans(self, s, t):
        pc, x, y, z = s["pc"], s["x"], s["y"], s["z"]
        zero = self.zero()
        keep = And(t["x"] == x, t["y"] == y, t["z"] == z)
        return And(t["a"] == s["a"], t["b"] == s["b"], Or(
            And(pc == INIT, t["pc"] == SKIP, t["x"] == s["a"], t["y"] == s["b"], t["z"] == zero),
            And(pc == SKIP, y == zero, t["pc"] == STOP, keep),
            And(pc == SKIP, y != zero, self.even(y), t["pc"] == LEFT, keep),
            And(pc == SKIP, y != zero, Not(self.even(y)), t["pc"] == RIGHT, keep),
            And(pc == LEFT, t["pc"] == If(self.ovf_left(s), ERROR, SKIP),
                t["x"] == x + x, t["y"] == LShR(y, 1), t["z"] == z),
            And(pc == RIGHT, t["pc"] == If(self.ovf_right(s), ERROR, SKIP),
                t["x"] == x, t["y"] == y - 1, t["z"] == z + x),
            And(Or(pc == STOP, pc == ERROR), t["pc"] == pc, keep)))

    def error(self, s):
        return s["pc"] == ERROR

    def safe(self, s):
        return s["pc"] != ERROR

    def terminal(self, s):
        return Or(s["pc"] == STOP, s["pc"] == ERROR)

    # -------------------------------------------------------- propiedades
    def inv_mod(self, s):
        """pc ≠ init → x·y + z = a·b  (módulo 2^n)"""
        return Implies(s["pc"] != INIT, s["x"] * s["y"] + s["z"] == s["a"] * s["b"])

    def exact_eq(self, s):
        E = self.E
        return E(s["x"]) * E(s["y"]) + E(s["z"]) == E(s["a"]) * E(s["b"])

    def inv_exact(self, s):
        """pc ∉ {init, error} → x·y + z = a·b  (exacto)"""
        return Implies(And(s["pc"] != INIT, s["pc"] != ERROR), self.exact_eq(s))

    def inv_equiv(self, s):
        """pc ≠ init → (x·y + z = a·b exacto  ⇔  pc ≠ error)"""
        return Implies(s["pc"] != INIT, self.exact_eq(s) == (s["pc"] != ERROR))

    def aux(self, s):
        """pc = left → y par ∧ y ≠ 0;   pc = right → y impar"""
        y = s["y"]
        return And(Implies(s["pc"] == LEFT, And(self.even(y), y != self.zero())),
                   Implies(s["pc"] == RIGHT, Not(self.even(y))))

    def inv_strong(self, s, pre):
        """Invariante reforzado del apartado (c)."""
        return And(s["pc"] != ERROR, pre(s), self.aux(s),
                   Implies(s["pc"] != INIT, self.exact_eq(s)))

    # ---------------------------------------------------------- utilidades
    def value(self, m, s):
        return (str(m.eval(s["pc"], model_completion=True)),) + tuple(
            m.eval(s[v], model_completion=True).as_long() for v in "abxyz")

    def solver(self, timeout_ms=None):
        S = Solver()
        if timeout_ms:
            S.set("timeout", timeout_ms)
        return S

    @staticmethod
    def verdict(r):
        return True if r == unsat else (False if r == sat else None)

    # ----------------------------------------------------------------- BMC
    def bmc(self, bad, K, pre=None, timeout_ms=None):
        """Busca init -> ... -> s_k con bad(s_k), k ≤ K.  Devuelve (k, traza) o (None, None)."""
        S = self.solver(timeout_ms)
        st = [self.declare(0)]
        S.add(self.init(st[0], pre))
        for k in range(K + 1):
            r = S.check(bad(st[k]))
            if r == sat:
                m = S.model()
                return k, [self.value(m, s) for s in st]
            if r != unsat:
                raise TimeoutError(f"BMC: {r} en k={k}")
            if k < K:
                st.append(self.declare(k + 1))
                S.add(self.trans(st[k], st[k + 1]))
        return None, None

    # ---------------------------------------------------------- k-inducción
    def kind_step(self, prop, k, timeout_ms=None):
        """Paso inductivo: prop(s_0..s_{k-1}) ∧ T ∧ ¬prop(s_k).  ("valid"|"cex"|"timeout", traza)."""
        S = self.solver(timeout_ms)
        st = [self.declare(f"i{x}") for x in range(k + 1)]
        for x in range(k):
            S.add(prop(st[x]), self.trans(st[x], st[x + 1]))
        S.add(Not(prop(st[k])))
        r = S.check()
        if r == unsat:
            return "valid", None
        if r == sat:
            m = S.model()
            return "cex", [self.value(m, s) for s in st]
        return "timeout", None

    def kinduction(self, prop, K, pre=None, timeout_ms=None):
        """k-inducción k = 1..K: caso base con BMC hasta k-1 y paso inductivo."""
        log = []
        for k in range(1, K + 1):
            kb, tr = self.bmc(lambda s: Not(prop(s)), k - 1, pre, timeout_ms)
            if kb is not None:
                return {"result": "cex", "k": kb, "trace": tr, "log": log}
            r, cex = self.kind_step(prop, k, timeout_ms)
            log.append((k, r, cex))
            if r != "cex":
                return {"result": "proved" if r == "valid" else "timeout", "k": k, "log": log}
        return {"result": "unknown", "k": K, "log": log}

    def check_inductive(self, inv, prop, pre=None, timeout_ms=None):
        """Init → Inv,  Inv ∧ T → Inv',  Inv → Prop  (True / False / None = timeout)."""
        s, t = self.declare("a"), self.declare("b")
        res = {}
        for name, f in [("Init → Inv", And(self.init(s, pre), Not(inv(s)))),
                        ("Inv ∧ T → Inv'", And(inv(s), self.trans(s, t), Not(inv(t)))),
                        ("Inv → Prop", And(inv(s), Not(prop(s))))]:
            S = self.solver(timeout_ms)
            S.add(f)
            res[name] = self.verdict(S.check())
        return res


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.1 Comprobación del SFOTS frente al simulador

    El programa es **determinista**: fijados $a$ y $b$ hay una única ejecución, así que BMC no tiene
    elección y su traza tiene que coincidir exactamente con la del simulador (nodos, variables y también
    el error). Desarrollamos $\mathsf{T}$ una sola vez durante $4n+1$ pasos (más que la ejecución más larga,
    ver sección 6) y probamos cada par $(a,b)$ fijándolo con suposiciones.

    * **exhaustivo** para $n=4$ (256 pares) y $n=6$ (4096 pares);
    * **aleatorio** para $n=8$ y $n=16$ (pares cualesquiera y pares con $a,b<2^{n/2}$);
    * al revés: Z3 **acepta** las trazas del simulador y **rechaza** una traza manipulada.
    """)
    return


@app.function
def crosscheck(M, pairs):
    # [LLM]
    """Compara, para cada (a,b), la traza de Z3 con la del simulador.  Devuelve los fallos."""
    K = 4 * M.n + 1
    S = Solver()
    st = [M.declare(k) for k in range(K + 1)]
    S.add(M.init(st[0]))
    for k in range(K):
        S.add(M.trans(st[k], st[k + 1]))
    bad = []
    for a, b in pairs:
        sim = simulate(a, b, M.n)
        if S.check(st[0]["a"] == a, st[0]["b"] == b) != sat:
            bad.append((a, b))
            continue
        m = S.model()
        z3t = [M.value(m, s) for s in st]
        ok = z3t[0][0] == "init" and len(sim) <= K + 1
        for (pc, x, y, z), v in zip(sim[1:], z3t[1:]):
            ok = ok and (pc, x, y, z) == (v[0], v[3], v[4], v[5])
        last = z3t[len(sim) - 1]
        ok = ok and all(v == last for v in z3t[len(sim):])   # el terminal se repite
        if not ok:
            bad.append((a, b))
    return bad


@app.function
def trace_accepted(M, trace, a, b):
    # [LLM]
    """¿Acepta Z3 la traza del simulador?  Init(s_0) y T(s_x, s_x+1) con valores concretos
    (en init x, y, z son libres)."""
    s, t = M.declare("s"), M.declare("t")
    T = M.trans(s, t)

    def sub(f, st, v):
        pc, x, y, z = v
        pairs = [(st["pc"], NODE[pc]), (st["a"], BitVecVal(a, M.n)), (st["b"], BitVecVal(b, M.n))]
        pairs += [(st[k], BitVecVal(val, M.n)) for k, val in zip("xyz", (x, y, z)) if val is not None]
        return substitute(f, pairs)

    if not is_true(simplify(sub(M.init(s), s, trace[0]))):
        return False
    for u, v in zip(trace, trace[1:]):
        S = Solver()
        S.add(sub(sub(T, s, u), t, v))
        if S.check() != sat:
            return False
    return True


@app.function
def show_trace(tr, title=""):
    # [LLM]
    """Tabla markdown de una traza de Z3 (pc, a, b, x, y, z)."""
    rows = [f"| {k} | `{v[0]}` | {v[1]} | {v[2]} | {v[3]} | {v[4]} | {v[5]} |" for k, v in enumerate(tr)]
    return mo.md((f"**{title}**\n\n" if title else "")
                 + "| paso | pc | a | b | x | y | z |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows))


@app.cell
def _():
    # [LLM] comprobación cruzada
    _rng = random.Random(0)
    _res = []
    for _n in (4, 6):
        _t = time.time()
        _bad = crosscheck(MultSFOTS(_n), [(a, b) for a in range(1 << _n) for b in range(1 << _n)])
        _res.append(f"* {'✅' if not _bad else '❌'} n={_n}, exhaustivo ({4 ** _n} pares): "
                    f"{len(_bad)} diferencias ({time.time() - _t:.1f} s)")
    for _n in (8, 16):
        _pairs = ([(_rng.randrange(1 << _n), _rng.randrange(1 << _n)) for _ in range(100)]
                  + [(_rng.randrange(1 << (_n // 2)), _rng.randrange(1 << (_n // 2))) for _ in range(100)])
        _t = time.time()
        _bad = crosscheck(MultSFOTS(_n), _pairs)
        _res.append(f"* {'✅' if not _bad else '❌'} n={_n}, 200 pares aleatorios: "
                    f"{len(_bad)} diferencias ({time.time() - _t:.1f} s)")
    _M8 = MultSFOTS(8)
    _tr = simulate(200, 3, 8)
    _manip = list(_tr)
    _manip[3] = (_manip[3][0], _manip[3][1] + 1, _manip[3][2], _manip[3][3])
    _res.append(f"* {'✅' if trace_accepted(_M8, _tr, 200, 3) else '❌'} Z3 acepta la traza del simulador "
                f"para a=200, b=3, n=8 (termina en `{_tr[-1][0]}`)")
    _res.append(f"* {'✅' if not trace_accepted(_M8, _manip, 200, 3) else '❌'} Z3 rechaza la misma traza manipulada")
    _err4 = sum(simulate(a, b, 4)[-1][0] == "error" for a in range(16) for b in range(16))
    _big4 = sum(a * b >= 16 for a in range(16) for b in range(16))
    mo.md("\n".join(_res) + f"""

    Observación: con $n=4$ el simulador acaba en `error` en **{_err4}** de los 256 pares, y hay exactamente
    **{_big4}** pares con $a\\cdot b\\ge 16$. Parece que **el error ocurre sse $a\\cdot b\\ge 2^n$**; lo
    demostramos en la sección 6.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. (b) ¿Es $x\cdot y+z=a\cdot b$ un invariante?

    La propiedad sólo tiene sentido desde que se sale de `init` (antes, $x,y,z$ no están asignados):
    $P_{\mathrm{mod}}(s)\equiv pc\neq\mathsf{init}\to x\cdot y+z=a\cdot b$, con la aritmética de los `BitVec`,
    es decir **módulo $2^n$**.

    ### 5.1 Módulo $2^n$
    """)
    return


@app.cell
def _(N_BITS, TIMEOUT_MS):
    # [LLM]
    M = MultSFOTS(N_BITS)
    _t = time.time()
    kind_mod = M.kinduction(M.inv_mod, 4, timeout_ms=TIMEOUT_MS)
    _dt = time.time() - _t
    _cex1 = kind_mod["log"][0][2]
    mo.vstack([
        mo.md(f"**n={N_BITS}.** Resultado: **{kind_mod['result']}** con k={kind_mod['k']} ({_dt:.1f} s). "
              + "; ".join(f"k={k}: paso inductivo **{r}**" for k, r, _ in kind_mod["log"])),
        show_trace(_cex1, "Contraejemplo del paso inductivo con k=1"),
    ])
    return M, kind_mod


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Por qué falla con $k=1$.** El contraejemplo es un estado en `left` con $y$ **impar**. `LShR` descarta
    el bit bajo, así que $(2x)\cdot\lfloor y/2\rfloor = x\cdot(y-1)\neq x\cdot y$ y la igualdad se rompe. Ese
    estado es **inalcanzable**: a `left` sólo se llega desde `skip` por la ligación $y\neq0\wedge\mathrm{even}(y)$,
    y `skip` no cambia las variables.

    **Por qué basta $k=2$.** En el paso inductivo con $k=2$, un estado $s_1$ en `left` tiene un predecesor
    $s_0$ en el camino, que sólo puede ser `skip` con $y$ par. El resto de transiciones conserva la igualdad
    directamente: `right` da $x(y-1)+(z+x)=xy+z$, e `init` da $a\cdot b+0$.

    **Pero el invariante módulo $2^n$ no garantiza nada sobre el resultado.** Como
    $(2x)\cdot(y/2)\equiv x\cdot y$ y $z+x$ se calcula también módulo $2^n$, la igualdad **sigue siendo cierta
    cuando hay overflow**: se cumple también en el nodo `error`. Lo vemos con una traza de BMC hasta `error`:
    """)
    return


@app.cell
def _(M):
    # [LLM] traza hasta error: el invariante módulo 2^n se cumple, el exacto no
    _k, _tr = M.bmc(M.error, 10)
    _a, _b = _tr[-1][1], _tr[-1][2]
    _x, _y, _z = _tr[-1][3:]
    _mod = (_x * _y + _z) % (1 << M.n) == (_a * _b) % (1 << M.n)
    _ex = _x * _y + _z == _a * _b
    mo.vstack([show_trace(_tr, f"BMC: error alcanzable en k={_k} (n={M.n}, sin precondición)"),
               mo.md(f"""En el estado de error: $x\\cdot y+z = {_x * _y + _z}$ y $a\\cdot b = {_a * _b}$.
               Módulo $2^{{{M.n}}}$ son iguales: {"✅" if _mod else "❌"}.  Exactamente iguales: {"sí" if _ex else "**no**"}.""")])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.2 Con la cuenta exacta

    Calculamos en $2n$ bits: $\overline{x}\,\overline{y}+\overline{z}=\overline{a}\,\overline{b}$ (cuenta
    exacta, sin desbordamiento posible). Comprobamos dos propiedades con $k$-inducción:

    * $P_{\mathrm{ex}}\equiv pc\notin\{\mathsf{init},\mathsf{error}\}\to\overline{x}\,\overline{y}+\overline{z}=\overline{a}\,\overline{b}$;
    * $P_{\Leftrightarrow}\equiv pc\neq\mathsf{init}\to\big(\overline{x}\,\overline{y}+\overline{z}=\overline{a}\,\overline{b}\;\Leftrightarrow\;pc\neq\mathsf{error}\big)$:
      la cuenta exacta **sólo deja de cumplirse en `error`** (y allí siempre falla: al desbordar se pierde $2^n$).

    Aquí Z3 tiene que razonar sobre **multiplicadores de $2n$ bits**, lo que con `BitVec` es muy caro: con
    $n=8$ el paso inductivo ya no termina en minutos (sección 7). Por eso lo hacemos en `BitVec` con
    $n=$ `N_SMALL` y, para tamaños mayores, con un **gemelo entero** del SFOTS (sección 5.3).
    """)
    return


@app.cell
def _(N_SMALL, TIMEOUT_MS):
    # [LLM]
    Ms = MultSFOTS(N_SMALL)
    _out = []
    for _name, _p in [("P_ex", Ms.inv_exact), ("P_⇔", Ms.inv_equiv)]:
        _t = time.time()
        _r = Ms.kinduction(_p, 3, timeout_ms=TIMEOUT_MS)
        _out.append(f"* `{_name}` (BitVec, n={N_SMALL}): **{_r['result']}** con k={_r['k']} "
                    f"({'; '.join(f'k={k}: {r}' for k, r, _ in _r['log'])}) — {time.time() - _t:.1f} s")
    mo.md("\n".join(_out) + "\n\nEl contraejemplo con k=1 es el mismo de 5.1 (`left` con y impar).")
    return (Ms,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.3 Gemelo entero para escalar

    El problema de las multiplicaciones exactas no está en el modelo sino en cómo las resuelve Z3: con
    `BitVec` las convierte en circuitos multiplicadores y SAT tiene que probar que dos circuitos son
    equivalentes (incluso $(2x)\cdot(y/2)=x\cdot y$ es difícil para SAT). Por eso construimos un **gemelo
    entero** del SFOTS: las mismas transiciones con variables `Int` en $[0,2^n)$ y el overflow explícito
    ($2x\ge2^n$, $z+x\ge2^n$, restando $2^n$ al resultado). Z3 lo resuelve con su procedimiento de aritmética
    no lineal, que sí sabe manipular polinomios.

    Que el gemelo es fiel se comprueba igual que el SFOTS: mismas trazas que el simulador (exhaustivo con
    $n=4$, aleatorio con $n=16$) y los mismos contraejemplos.
    """)
    return


@app.class_definition
class MultInt(MultSFOTS):
    # [LLM]
    """Gemelo entero del SFOTS: variables Int en [0, 2^n), overflow explícito."""

    def declare(self, k):
        return {"pc": Const(f"pc_{k}", Node), **{v: Int(f"{v}_{k}") for v in "abxyz"}}

    def in_range(self, s):
        return And([And(0 <= s[v], s[v] < 2 ** self.n) for v in "abxyz"])

    def even(self, v):
        return v % 2 == 0

    def E(self, v):
        return v

    def zero(self):
        return 0

    def ovf_left(self, s):
        return 2 * s["x"] >= 2 ** self.n

    def ovf_right(self, s):
        return s["z"] + s["x"] >= 2 ** self.n

    def pre_half(self, s):
        h = 2 ** (self.n // 2)
        return And(s["a"] < h, s["b"] < h)

    def pre_prod(self, s):
        return s["a"] * s["b"] < 2 ** self.n

    def trans(self, s, t):
        pc, x, y, z, Mx = s["pc"], s["x"], s["y"], s["z"], 2 ** self.n
        keep = And(t["x"] == x, t["y"] == y, t["z"] == z)
        return And(self.in_range(s), self.in_range(t), t["a"] == s["a"], t["b"] == s["b"], Or(
            And(pc == INIT, t["pc"] == SKIP, t["x"] == s["a"], t["y"] == s["b"], t["z"] == 0),
            And(pc == SKIP, y == 0, t["pc"] == STOP, keep),
            And(pc == SKIP, y != 0, y % 2 == 0, t["pc"] == LEFT, keep),
            And(pc == SKIP, y != 0, y % 2 == 1, t["pc"] == RIGHT, keep),
            And(pc == LEFT, t["pc"] == If(self.ovf_left(s), ERROR, SKIP),
                t["x"] == If(self.ovf_left(s), 2 * x - Mx, 2 * x), t["y"] == y / 2, t["z"] == z),
            And(pc == RIGHT, t["pc"] == If(self.ovf_right(s), ERROR, SKIP),
                t["x"] == x, t["y"] == y - 1, t["z"] == If(self.ovf_right(s), z + x - Mx, z + x)),
            And(Or(pc == STOP, pc == ERROR), t["pc"] == pc, keep)))

    def exact_eq(self, s):
        return s["x"] * s["y"] + s["z"] == s["a"] * s["b"]


@app.cell
def _(N_BITS, TIMEOUT_MS):
    # [LLM] fidelidad del gemelo y pruebas exactas con n = N_BITS y n = 64
    _rng = random.Random(1)
    _c4 = crosscheck(MultInt(4), [(a, b) for a in range(16) for b in range(16)])
    _c16 = crosscheck(MultInt(16), [(_rng.randrange(1 << 16), _rng.randrange(1 << 16)) for _ in range(100)])
    _out = [f"* {'✅' if not _c4 else '❌'} gemelo entero = simulador, n=4 exhaustivo",
            f"* {'✅' if not _c16 else '❌'} gemelo entero = simulador, n=16, 100 pares aleatorios"]
    for _n in (N_BITS, 64):
        _Mi = MultInt(_n)
        for _name, _p in [("P_ex", _Mi.inv_exact), ("P_⇔", _Mi.inv_equiv)]:
            _t = time.time()
            _r = _Mi.kinduction(_p, 3, timeout_ms=TIMEOUT_MS)
            _out.append(f"* `{_name}` (gemelo entero, n={_n}): **{_r['result']}** con k={_r['k']} "
                        f"({'; '.join(f'k={k}: {r}' for k, r, _ in _r['log'])}) — {time.time() - _t:.2f} s")
    mo.md("\n".join(_out) + """

    **Conclusión (b):** $x\\cdot y+z=a\\cdot b$ **es un invariante**, probado con $k$-inducción con $k=2$
    ($k=1$ falla por estados inalcanzables). Módulo $2^n$ se cumple siempre, incluso en `error`, y por eso no
    dice nada sobre la corrección. Con la cuenta exacta se cumple en todos los nodos alcanzables **excepto
    `error`**, donde siempre falla.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. (c) Seguridad con $a,b<2^{n/2}$

    ### 6.1 Sin precondición el error es alcanzable
    """)
    return


@app.cell
def _(M):
    # [LLM]
    _k, _tr = M.bmc(M.error, 10)
    _sim = simulate(_tr[0][1], _tr[0][2], M.n)
    _same = [s[0] for s in _tr] == [s[0] for s in _sim] and all(
        (u[3], u[4], u[5]) == v[1:] for u, v in zip(_tr[1:], _sim[1:]))
    mo.vstack([show_trace(_tr, f"BMC (n={M.n}): error en k={_k}"),
               mo.md(f"Es la traza más corta posible (init → skip → left → error). "
                     f"El simulador da la misma ejecución: {'✅' if _same else '❌'}")])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.2 $k$-inducción directa sobre $\neg\mathsf{Error}$

    Con $\mathsf{Init}\equiv pc=\mathsf{init}\wedge a<2^{n/2}\wedge b<2^{n/2}$, aumentamos $k$ hasta que el
    paso inductivo sea válido.

    **Por qué funciona y con qué $k$.** En el paso inductivo $s_0$ es un estado **arbitrario** (no alcanzable),
    con cualquier $x,y,z$, así que hay caminos cortos sin error que acaban en error (por ejemplo, $x$ cerca de
    $2^n$ en `left`). Pero **desde cualquier estado** el programa llega a un nodo terminal en un número acotado
    de pasos: cada vuelta divide $y$ por 2 o le resta 1. El peor caso es $y=2^n-1$: $n$ restas y $n-1$
    divisiones, $2n-1$ vueltas de 2 transiciones, y el camino de error más largo tiene
    $1+2(2n-1)=4n-1$ transiciones (por ejemplo desde `init` con $b=2^n-1$, o desde `right` con $y=0$, que da
    la vuelta a $2^n-1$). Por tanto un camino de $4n$ pasos sin error ya ha llegado a `stop` y no puede acabar
    en error: **el paso inductivo es válido exactamente a partir de $k=4n$**. El caso base (BMC hasta $4n-1$
    con la precondición) no encuentra error.

    Las transiciones sólo tienen sumas y desplazamientos (no hay multiplicaciones), así que esto escala bien.
    """)
    return


@app.function
def kind_sweep(M, prop, kmax, timeout_ms=None):
    # [LLM]
    """Paso inductivo para k = 1..kmax: primer k válido, lista de (k, resultado, tiempo) y último contraejemplo."""
    log, last = [], None
    for k in range(1, kmax + 1):
        t = time.time()
        r, cex = M.kind_step(prop, k, timeout_ms)
        log.append((k, r, round(time.time() - t, 3)))
        if r != "cex":
            return (k if r == "valid" else None), log, last
        last = cex
    return None, log, last


@app.cell
def _(M, TIMEOUT_MS):
    # [LLM]
    _t = time.time()
    kdir, _log, _last = kind_sweep(M, M.safe, 4 * M.n + 3, TIMEOUT_MS)
    _dt = time.time() - _t
    _kb, _ = M.bmc(M.error, kdir - 1, M.pre_half, TIMEOUT_MS)
    mo.vstack([
        mo.md(f"""**n={M.n}:** el paso inductivo falla para k = 1 … {kdir - 1} y es **válido con k = {kdir}**
        (= 4n = {4 * M.n}); {_dt:.1f} s en total. Caso base (BMC hasta k−1 = {kdir - 1} con la precondición):
        {"**ningún error** ✅" if _kb is None else "error en " + str(_kb)}.
        **Propiedad (c) probada.**

        El último contraejemplo (k = {kdir - 1}) es un camino de {kdir - 1} pasos sin error que acaba en error,
        desde un estado inalcanzable:"""),
        show_trace(_last),
    ])
    return (kdir,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.3 Invariante reforzado ($k=1$)

    La razón de la seguridad es que, mientras $x\cdot y+z=a\cdot b<2^n$, ninguna operación puede desbordar:

    * en `left`: $2x\cdot(y/2)=x\cdot y\le a\cdot b<2^n$ y $y/2\ge1$, luego $2x<2^n$;
    * en `right`: $z+x\le z+x\cdot y=a\cdot b<2^n$.

    Para que sea **1-inductivo** hay que añadir lo que se sabe del flujo de control (si no, `left` con $y$
    impar o `right` con $y=0$ rompen la igualdad) y la precondición (que $a,b$ conservan):

    $$\mathsf{Inv}\equiv pc\neq\mathsf{error}\wedge \mathsf{pre}(a,b)\wedge \mathsf{Aux}\wedge\big(pc\neq\mathsf{init}\to\overline{x}\,\overline{y}+\overline{z}=\overline{a}\,\overline{b}\big)$$

    con $\mathsf{Aux}\equiv(pc=\mathsf{left}\to y\text{ par}\wedge y\neq0)\wedge(pc=\mathsf{right}\to y\text{ impar})$.

    **Extra.** La condición del enunciado es **suficiente pero no necesaria**. Con la precondición más débil
    $a\cdot b<2^n$ el mismo invariante también es inductivo. Y el recíproco es cierto: si $a\cdot b\ge2^n$,
    **toda** ejecución acaba en `error`. Como toda ejecución termina en $4n$ pasos (sección 7), basta con
    comprobar con BMC que $pc_{4n}=\mathsf{stop}$ es imposible. Así queda demostrado que
    **el error es inalcanzable sse $a\cdot b<2^n$**.
    """)
    return


@app.function
def error_iff_product(M, timeout_ms=None):
    # [LLM]
    """Recíproco: con a·b ≥ 2^n, ninguna ejecución de 4n pasos acaba en stop (todas acaban en error)."""
    K = 4 * M.n
    S = M.solver(timeout_ms)
    st = [M.declare(k) for k in range(K + 1)]
    S.add(M.init(st[0], lambda s: Not(M.pre_prod(s))))
    for k in range(K):
        S.add(M.trans(st[k], st[k + 1]))
    S.add(st[K]["pc"] == STOP)
    return M.verdict(S.check())


@app.cell
def _(M, N_BITS, TIMEOUT_MS):
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    _rows = []
    for _name, _MM, _pre in [("a,b < 2^(n/2)", M, M.pre_half), ("a·b < 2^n", M, M.pre_prod)]:
        _t = time.time()
        _r = _MM.check_inductive(lambda s, p=_pre: _MM.inv_strong(s, p), _MM.safe, _pre, TIMEOUT_MS)
        _rows.append(f"| BitVec n={N_BITS} | {_name} | " + " | ".join(_sym[v] for v in _r.values())
                     + f" | {time.time() - _t:.2f} |")
    for _n in (N_BITS, 64):
        _Mi = MultInt(_n)
        for _name, _pre in [("a,b < 2^(n/2)", _Mi.pre_half), ("a·b < 2^n", _Mi.pre_prod)]:
            _t = time.time()
            _r = _Mi.check_inductive(lambda s, p=_pre: _Mi.inv_strong(s, p), _Mi.safe, _pre, TIMEOUT_MS)
            _rows.append(f"| gemelo entero n={_n} | {_name} | " + " | ".join(_sym[v] for v in _r.values())
                         + f" | {time.time() - _t:.2f} |")
    _t = time.time()
    _conv = error_iff_product(M, TIMEOUT_MS)
    _dt = time.time() - _t
    # comprobación: con una precondición demasiado débil el invariante NO es inductivo
    _weak = lambda s: And(ULT(s["a"], BitVecVal((1 << (N_BITS // 2)) + 1, N_BITS)),
                          ULT(s["b"], BitVecVal((1 << (N_BITS // 2)) + 1, N_BITS)))
    _rw = M.check_inductive(lambda s: M.inv_strong(s, _weak), M.safe, _weak, TIMEOUT_MS)
    mo.md("| modelo | precondición | Init → Inv | Inv ∧ T → Inv' | Inv → ¬Error | tiempo (s) |\n"
          "|---|---|---|---|---|---|\n" + "\n".join(_rows) + f"""

    * Recíproco (BitVec, n={N_BITS}): con $a\\cdot b\\ge2^n$ ninguna ejecución acaba en `stop`:
      {_sym[_conv]} ({_dt:.2f} s).
    * Control: con la precondición demasiado débil $a,b\\le2^{{n/2}}$ el paso inductivo **falla**
      ({_sym[_rw["Inv ∧ T → Inv'"]]}), como debe ser ($2^{{n/2}}\\cdot2^{{n/2}}=2^n$ desborda).

    **Conclusión (c):** con $a,b<2^{{n/2}}$ el error es inalcanzable. Lo prueban tanto la $k$-inducción directa
    con $k=4n$ como el invariante reforzado con $k=1$. Además, el error es inalcanzable **sse $a\\cdot b<2^n$**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. (d) Terminación

    **Propiedad de animación:** $\mathsf{F}\,(pc\in\{\mathsf{stop},\mathsf{error}\})$ en toda ejecución, para
    cualesquiera $a,b$ (sin precondición: llegar a `error` también es terminar).

    **Prueba con una función de ranking.** Usamos la medida $V(s)=2^n$ si $pc=\mathsf{init}$ y $V(s)=y$ en
    los demás nodos, con $n+1$ bits porque $2^n$ no cabe en $n$. Hay que probar tres cosas:

    1. **Invariante auxiliar** $\mathsf{Aux}$ (1-inductivo): en `left` $y$ es par y $\neq0$; en `right`, $y$ es impar.
       Sin él, `left` con $y=0$ no haría bajar $V$.
    2. **No hay bloqueos:** todo estado tiene sucesor ($\neg\exists s'.\,\mathsf{T}(s,s')$ es insatisfacible). Si
       no, una traza podría quedarse parada en un nodo no terminal.
    3. **$V$ decrece cada 2 transiciones:** para todo $s_0\to s_1\to s_2$ con $\mathsf{Aux}(s_0)$ y $s_0,s_1,s_2$ no
       terminales, $V(s_2)<V(s_0)$. Los cuatro casos son: `skip→left/right→skip` ($y$ baja),
       `left→skip→·` ($y/2<y$), `right→skip→·` ($y-1<y$) e `init→skip→·` ($b<2^n$).

    Como $V$ es un natural, no puede decrecer indefinidamente, así que toda traza llega a un nodo terminal.

    **Prueba por *look-ahead* y cota exacta.** Con BMC y $a,b$ libres: en el paso $4n$ "no terminal" es
    insatisfacible (**toda** ejecución ha terminado en $4n$ pasos) y en el paso $4n-1$ es satisfacible (la cota
    no se puede bajar). El testigo debe ser $b=2^n-1$: $1+2(2n-1)+1=4n$ transiciones.
    """)
    return


@app.function
def no_deadlock(M, timeout_ms=None):
    # [LLM]
    """Todo estado tiene sucesor: (∀t. ¬T(s,t)) es insatisfacible."""
    s, t = M.declare("d"), M.declare("e")
    S = M.solver(timeout_ms)
    S.add(ForAll(list(t.values()), Not(M.trans(s, t))))
    return M.verdict(S.check())


@app.function
def rank(M, s):
    # [LLM]
    """V(s) = 2^n en init, y en el resto (n+1 bits)."""
    return If(s["pc"] == INIT, BitVecVal(1 << M.n, M.n + 1), ZeroExt(1, s["y"]))


@app.function
def ranking_check(M, timeout_ms=None):
    # [LLM]
    """Aux(s0) ∧ T(s0,s1) ∧ T(s1,s2) ∧ s0,s1,s2 no terminales ∧ ¬(V(s2) < V(s0)) es unsat."""
    s0, s1, s2 = M.declare("r0"), M.declare("r1"), M.declare("r2")
    S = M.solver(timeout_ms)
    S.add(M.aux(s0), M.trans(s0, s1), M.trans(s1, s2),
          Not(M.terminal(s0)), Not(M.terminal(s1)), Not(M.terminal(s2)),
          Not(ULT(rank(M, s2), rank(M, s0))))
    return M.verdict(S.check())


@app.function
def termination_bound(M, timeout_ms=None):
    # [LLM]
    """BMC de 4n pasos con a, b libres: (¿no terminal posible en 4n-1?, testigo, ¿no terminal imposible en 4n?)."""
    K = 4 * M.n
    S = M.solver(timeout_ms)
    st = [M.declare(k) for k in range(K + 1)]
    S.add(M.init(st[0]))
    for k in range(K):
        S.add(M.trans(st[k], st[k + 1]))
    r1 = S.check(Not(M.terminal(st[K - 1])))
    wit = M.value(S.model(), st[0]) if r1 == sat else None
    r2 = S.check(Not(M.terminal(st[K])))
    return r1 == sat, wit, M.verdict(r2)


@app.cell
def _(M, TIMEOUT_MS):
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    _ra = M.check_inductive(M.aux, M.aux, None, TIMEOUT_MS)
    _nd = no_deadlock(M, TIMEOUT_MS)
    _rk = ranking_check(M, TIMEOUT_MS)
    _t = time.time()
    _ok1, _wit, _ok2 = termination_bound(M, TIMEOUT_MS)
    _dt = time.time() - _t
    _sim = simulate(_wit[1], _wit[2], M.n)
    mo.md(f"""
    **n={M.n}:**

    1. `Aux` es inductivo: {" ".join(_sym[v] for v in _ra.values())}
    2. Sin bloqueos: {_sym[_nd]}
    3. $V$ decrece cada 2 transiciones: {_sym[_rk]}

    ⇒ **el programa termina para cualesquiera $a,b$.**

    *Look-ahead*: en el paso 4n−1 = {4 * M.n - 1} hay una ejecución sin terminar: {"✅" if _ok1 else "❌"}
    (testigo $a={_wit[1]}$, $b={_wit[2]}$ $=2^{{{M.n}}}-1$: {"✅" if _wit[2] == (1 << M.n) - 1 else "no"});
    en el paso 4n = {4 * M.n} todas han terminado: {_sym[_ok2]} ({_dt:.2f} s). El simulador con ese
    testigo termina en `{_sim[-1][0]}` tras {len(_sim) - 1} transiciones.

    La cota $4n$ es la misma $L$ que hace funcionar la $k$-inducción directa de la sección 6.2: las dos
    pruebas descansan sobre el mismo hecho (las ejecuciones son cortas desde **cualquier** estado).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Escalabilidad

    Repetimos todas las verificaciones con $n=4,8,10,12,16$ y medimos los tiempos, con un límite de
    60 s por prueba (⏱ = no termina). Las pruebas con multiplicaciones se hacen en `BitVec` y en el gemelo
    entero. La tabla se lee de `bench_ex3.json` si existe; el botón la vuelve a calcular (unos 20 minutos).
    """)
    return


@app.function
def run_benchmark(ns=(4, 8, 10, 12, 16), timeout_ms=60_000):
    # [LLM]
    def timed(f):
        t = time.time()
        try:
            r = f()
        except TimeoutError:
            r = None
        return r, round(time.time() - t, 2)

    def ok(r):
        if isinstance(r, dict):
            r = (False if False in r.values() else (None if None in r.values() else True))
        return "ok" if r is True else ("⏱" if r is None else "FALLO")

    rows = []
    for n in ns:
        M, Mi, row = MultSFOTS(n), MultInt(n), {"n": n}

        def put(key, f, check=ok):
            r, t = timed(f)
            row[key] = t if check(r) == "ok" else f"{check(r)} ({t})"

        put("BMC error", lambda: M.bmc(M.error, 10, None, timeout_ms)[0] is not None)
        put("k-ind. directa (k=4n)", lambda: (lambda k: None if k is None else k == 4 * n)(
            kind_sweep(M, M.safe, 4 * n + 3, timeout_ms)[0]))
        put("mod k=2 [BV]", lambda: M.kinduction(M.inv_mod, 3, None, timeout_ms)["result"] == "proved"
            or None)
        put("exacto k=2 [BV]", lambda: M.kinduction(M.inv_exact, 3, None, timeout_ms)["result"] == "proved"
            or None)
        put("exacto k=2 [Int]", lambda: Mi.kinduction(Mi.inv_exact, 3, None, timeout_ms)["result"] == "proved"
            or None)
        put("⇔ k=2 [BV]", lambda: M.kinduction(M.inv_equiv, 3, None, timeout_ms)["result"] == "proved"
            or None)
        put("⇔ k=2 [Int]", lambda: Mi.kinduction(Mi.inv_equiv, 3, None, timeout_ms)["result"] == "proved"
            or None)
        put("inv. reforzado [BV]", lambda: M.check_inductive(
            lambda s: M.inv_strong(s, M.pre_half), M.safe, M.pre_half, timeout_ms))
        put("inv. reforzado [Int]", lambda: Mi.check_inductive(
            lambda s: Mi.inv_strong(s, Mi.pre_half), Mi.safe, Mi.pre_half, timeout_ms))
        put("inv. a·b<2^n [BV]", lambda: M.check_inductive(
            lambda s: M.inv_strong(s, M.pre_prod), M.safe, M.pre_prod, timeout_ms))
        put("inv. a·b<2^n [Int]", lambda: Mi.check_inductive(
            lambda s: Mi.inv_strong(s, Mi.pre_prod), Mi.safe, Mi.pre_prod, timeout_ms))
        put("recíproco a·b≥2^n [BV]", lambda: error_iff_product(M, timeout_ms))
        put("Aux", lambda: M.check_inductive(M.aux, M.aux, None, timeout_ms))
        put("sin bloqueos", lambda: no_deadlock(M, timeout_ms))
        put("ranking", lambda: ranking_check(M, timeout_ms))
        put("cota 4n", lambda: (lambda r: r[0] and r[2])(termination_bound(M, timeout_ms)) or None)
        rows.append(row)
    return rows


@app.cell
def _():
    bench_btn = mo.ui.run_button(label="Ejecutar el benchmark (unos 20 minutos)")
    bench_btn
    return (bench_btn,)


@app.cell
def _(bench_btn):
    # [LLM]
    _path = (mo.notebook_dir() or Path(".")) / "bench_ex3.json"
    if bench_btn.value:
        bench = run_benchmark()
        _path.write_text(json.dumps(bench, indent=1, ensure_ascii=False))
    elif _path.exists():
        bench = json.loads(_path.read_text())
    else:
        bench = None
    if bench:
        _keys = [k for k in bench[0] if k != "n"]
        _tbl = mo.md("| prueba | " + " | ".join(f"n={r['n']}" for r in bench) + " |\n|---|"
                     + "---|" * len(bench) + "\n"
                     + "\n".join(f"| {k} | " + " | ".join(str(r[k]) for r in bench) + " |" for k in _keys))
    else:
        _tbl = mo.md("*(sin resultados: pulsa el botón)*")
    _tbl
    return (bench,)


@app.cell
def _(bench):
    # [LLM] gráfica de tiempos (sólo las pruebas que terminan)
    mo.stop(not bench)
    _fig, _ax = plt.subplots(figsize=(8, 4.5))
    for _key in ["k-ind. directa (k=4n)", "mod k=2 [BV]", "exacto k=2 [BV]", "exacto k=2 [Int]",
                 "inv. reforzado [BV]", "inv. reforzado [Int]", "recíproco a·b≥2^n [BV]", "cota 4n"]:
        _pts = [(r["n"], r[_key]) for r in bench if isinstance(r.get(_key), (int, float))]
        if _pts:
            _ax.plot(*zip(*_pts), marker="o", label=_key,
                     linestyle="--" if "[Int]" in _key else "-")
    _ax.axhline(60, color="grey", linewidth=0.8, linestyle=":")
    _ax.text(4, 62, "límite 60 s", fontsize=8, color="grey")
    _ax.set_yscale("log")
    _ax.set_xlabel("n (bits)")
    _ax.set_ylabel("tiempo (s, escala log)")
    _ax.set_xticks([r["n"] for r in bench])
    _ax.grid(alpha=0.3)
    _ax.legend(fontsize=7, ncol=2)
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Análisis.**

    * **Sin multiplicaciones** (BMC, $k$-inducción directa, `Aux`, bloqueos, ranking, cota $4n$) todo escala bien.
      La $k$-inducción directa crece porque $k=4n$ también crece: se desarrollan $4n$ transiciones.
    * **Con multiplicaciones en `BitVec`** el coste explota, como esperábamos: Z3 tiene que probar que dos
      **circuitos multiplicadores** son equivalentes, un problema muy difícil para SAT. La cuenta exacta
      ($2n$ bits) deja de terminar a partir de $n=8$, el invariante módulo $2^n$ a partir de $n=12$, y el
      reforzado aguanta algo más porque las cotas sobre $a,b$ acotan los productos.
    * **El gemelo entero** resuelve las mismas pruebas en décimas de segundo para cualquier $n$: la aritmética
      no lineal de Z3 manipula los productos algebraicamente en vez de construir circuitos. El precio es
      tener un segundo modelo, cuya fidelidad hemos comprobado con el simulador.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 9. Conclusiones

    | Apartado | Resultado | Método |
    |---|---|---|
    | (a) SFOTS | 6 nodos, `BitVec` sin signo, overflow con `BVAddNoOverflow` | comprobado con el simulador (exhaustivo con n=4 y 6) |
    | (b) $x\cdot y+z=a\cdot b$ | **invariante** (módulo $2^n$ siempre; exacto en todo nodo salvo `error`) | $k$-inducción, $k=2$ ($k=1$ falla: `left` con $y$ impar) |
    | (c) seguridad con $a,b<2^{n/2}$ | **error inalcanzable**; de hecho sse $a\cdot b<2^n$ | $k$-inducción directa con $k=4n$; invariante reforzado con $k=1$ |
    | (d) terminación | **termina siempre**, en $\le4n$ transiciones (cota exacta) | ranking cada 2 pasos + `Aux` + sin bloqueos; *look-ahead* con BMC |

    * La $k$-inducción falla con $k$ pequeño por **estados inalcanzables**. Se arregla de dos maneras: aumentando
      $k$ hasta la longitud máxima de las ejecuciones o reforzando la propiedad con lo que se sabe del flujo de
      control (`Aux`).
    * El invariante módulo $2^n$ es cierto pero **no prueba la corrección**: también vale cuando hay overflow.
    * El cuello de botella son las **multiplicaciones en `BitVec`**; un modelo entero equivalente lo evita.
    """)
    return


if __name__ == "__main__":
    app.run()
