import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    # [LLM] Código generado con Claude (Anthropic, Claude Opus 5.5) — ver nota sobre LLM.
    import json
    import math
    import random
    import time
    from pathlib import Path

    import marimo as mo
    from z3 import (Z3_OP_UNINTERPRETED, And, BitVec, BitVecVal, BoolSort, BoolVal, BVAddNoOverflow,
                    Const, EnumSort, Extract, ForAll, Function, If, Implies, Int, IntVal, Not, Or,
                    Solver, SolverFor, Then, TryFor, ULE, ULT, ZeroExt, is_app, is_quantifier,
                    is_true, sat, simplify, substitute, substitute_vars, unknown, unsat)

    # [LLM] nodos del CFA
    Node, (INIT, LOOP, BODY, EXIT, STOP, ERR_OVF, ERR_A) = EnumSort(
        "Node", ["init", "loop", "body", "exit", "stop", "error_ovf", "error_assert"])
    NODE = {"init": INIT, "loop": LOOP, "body": BODY, "exit": EXIT, "stop": STOP,
            "error_ovf": ERR_OVF, "error_assert": ERR_A}

    # [LLM] predicados de los CHCs (uno por nodo no terminal) y errores de cada consulta
    NODOS = ("Loop", "Body", "Exit")
    NOMBRE = {"loop": "Loop", "body": "Body", "exit": "Exit"}
    OBJETIVO = {"ovf": {"error_ovf"}, "assert": {"error_assert"}, "ambos": {"error_ovf", "error_assert"},
                "ninguna": set()}
    CODIFICACIONES = {"BitVec": ("bv", False), "Int": ("int", False), "Int + q": ("int", True)}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TP3 · Ejercicio 2 — Raíz cuadrada entera: CFA, CHCs, mayor $B$ y terminación

    **Lógica Computacional 2026-2027** · Grupo G29

    > **Uso de LLM.** Todo el código Python de este notebook fue generado por
    > **Claude (Anthropic, modelo Claude Opus 5.5)** a partir de las decisiones de
    > modelado discutidas por el grupo con el LLM (sección 2) y fue probado por el grupo.
    > Las celdas generadas están marcadas con el comentario `# [LLM]`.
    > Diálogo completo con el LLM: **[ https://claude.ai/share/55477c5b-d746-4c5c-b535-fb4311ed5dce ]**.

    ## 1. El problema

    ```python
    1  INPUT n
    2  assume 0 <= n < B
    3  r, s, t = 0, 1, 1
    4  while s <= n:
    5      r, t = r + 1, t + 2
    6      s = s + t
    7  OUTPUT r
    8  assert r^2 <= n < (r+1)^2
    ```

    El programa calcula $r=\lfloor\sqrt n\rfloor$ **sumando impares**: $s$ recorre los cuadrados $1,4,9,\dots$
    ($s=(r+1)^2$) y $t$ los impares $1,3,5,\dots$ ($t=2r+1$). Las variables son enteros sin signo de $w$ bits
    ($w$ par) y el estado de error es el **overflow** en la suma $s+t$.

    Se pide:

    1. identificar el CFA: los nodos, las guardas, la *weakest pre-condition* de cada nodo y los nodos `error` y `stop`;
    2. escribir los dos sistemas de CHCs (orientado a las precondiciones y a las postcondiciones) y resolverlos con
       **Spacer** en `BitVec` (para $w$ pequeño) y en `Int`, documentando los límites;
    3. determinar el mayor $B$, en función de $w$, para el que `error` es inaccesible, y probar que el programa
       es seguro con $B$ e inseguro con $B+1$;
    4. probar que el programa termina siempre, con una función de *ranking* codificada en CHCs o con *look-aheads*.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Decisiones de modelado

    **Nodos.** Un único bloque `body` para las líneas 5 y 6, y **dos nodos de error**: `error_ovf` (el overflow del
    enunciado) y `error_assert` (el fallo del `assert`), para verificar las dos propiedades por separado.

    | nodo | acción | ramas (guarda → destino) |
    |---|---|---|
    | `init` | `assume n < B`; $r,s,t\leftarrow0,1,1$ | $n<B$ → `loop` (si no, no hay transición: el `assume` bloquea) |
    | `loop` | — | $s\le n$ → `body`; $s>n$ → `exit` |
    | `body` | $r,t,s\leftarrow r+1,\ t+2,\ s+(t+2)$ | overflow de $s+(t+2)$ → `error_ovf`; si no → `loop` |
    | `exit` | `assert` $r^2\le n<(r+1)^2$ | se cumple → `stop`; no se cumple → `error_assert` |
    | `stop`, `error_*` | terminales (se repiten, para que toda traza sea infinita) | |

    * La suma usa el $t$ **ya actualizado**: el overflow ocurre cuando $(r+1)^2+(2r+3)=(r+2)^2\ge2^w$.
    * $r+1$ y $t+2$ se calculan módulo $2^w$, como en la máquina; en estados alcanzables nunca dan la vuelta
      ($t=2r+1\le2^{w/2+1}$), así que el único error es el del enunciado.
    * En las ramas de error las variables no cambian.

    **Tres codificaciones del mismo CFA** (un único constructor):

    * `bv`: `BitVec` de $w$ bits sin signo (`ULE`, `ULT`), overflow con `BVAddNoOverflow` y el `assert` con la
      cuenta exacta en $2w$ bits (`ZeroExt`).
    * `int`: `Int` en $[0,2^w)$, overflow explícito ($s+t\ge2^w$) y suma módulo $2^w$ con `If`.
    * `sym`: como `int`, pero con $h$ **simbólico** ($h\ge2$ par, $2^w=h^2$): una sola prueba vale para **todo** $w$.

    **Variable fantasma $q=r^2$** (opcional en `int`/`sym`): $q\leftarrow0$ en `init` y $q\leftarrow q+2r+1$ en
    `body`. Con ella el `assert` es **lineal**: $q\le n<q+2r+1$. Sirve para ver cómo afecta la no linealidad a Spacer.

    **Herramientas.** Z3 (BMC, invariantes, condiciones de verificación, aritmética no lineal), Spacer para los
    CHCs y un **simulador en Python** como referencia independiente.
    """)
    return


@app.cell
def _():
    mo.mermaid("""
    graph TD
      init["init<br/>assume n &lt; B<br/>r,s,t ← 0,1,1"] -- "n &lt; B" --> loop
      loop -- "s ≤ n" --> body["body<br/>r,t,s ← r+1, t+2, s+(t+2)"]
      loop -- "s &gt; n" --> exit["exit<br/>assert r² ≤ n &lt; (r+1)²"]
      body -- "sin overflow" --> loop
      body -- "overflow" --> eo["error_ovf"]
      exit -- "se cumple" --> stop
      exit -- "no se cumple" --> ea["error_assert"]
    """)
    return


@app.cell
def _():
    # [LLM] Parámetros
    W_MAIN = 8          # w para los ejemplos detallados
    TIMEOUT_S = 30      # límite por llamada a Spacer en las celdas interactivas
    return TIMEOUT_S, W_MAIN


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Simulador (modelo de referencia)

    Ejecuta el CFA con enteros de Python y detecta el overflow comparando con $2^w$. Recorriendo **todos** los $n$
    de $w$ bits obtenemos el primer $n$ que desborda, que debe ser $B_{\max}=(2^{w/2}-1)^2$ (sección 6).
    """)
    return


@app.function
def b_max(w):
    # [LLM]
    return (2 ** (w // 2) - 1) ** 2


@app.function
def simular(n, w, B=None):
    # [LLM]
    """Ejecuta el CFA con enteros de Python.  Estados (pc, r, s, t) hasta un nodo terminal."""
    M = 2 ** w
    pc, r, s, t = "init", None, None, None
    tr = [(pc, r, s, t)]
    while pc not in ("stop", "error_ovf", "error_assert"):
        if pc == "init":
            if B is not None and not n < B:
                return tr                                   # el assume bloquea
            pc, r, s, t = "loop", 0, 1, 1
        elif pc == "loop":
            pc = "body" if s <= n else "exit"
        elif pc == "body":
            t2 = (t + 2) % M
            if s + t2 >= M:
                pc = "error_ovf"
            else:
                pc, r, s, t = "loop", (r + 1) % M, s + t2, t2
        elif pc == "exit":
            pc = "stop" if r * r <= n < (r + 1) ** 2 else "error_assert"
        tr.append((pc, r, s, t))
    return tr


@app.cell
def _():
    # [LLM] recorrido exhaustivo de todos los n (sin assume)
    _filas = []
    for _w in range(2, 17, 2):
        _t = time.time()
        _fin = [simular(_n, _w)[-1][0] for _n in range(2 ** _w)]
        _first = next((n for n, f in enumerate(_fin) if f == "error_ovf"), None)
        _ovf_tail = all(f == "error_ovf" for f in _fin[_first:]) if _first is not None else None
        _filas.append(f"| {_w} | {2 ** _w} | {_first} | {b_max(_w)} | {'✅' if _first == b_max(_w) else '❌'} | "
                      f"{'✅' if _ovf_tail else '❌'} | {_fin.count('error_assert')} | {time.time() - _t:.2f} |")
    mo.md("| w | valores de n | primer n con overflow | (2^(w/2)−1)² | coinciden | todos los n ≥ él desbordan | fallos del assert | tiempo (s) |\n"
          "|---|---|---|---|---|---|---|---|\n" + "\n".join(_filas)
          + "\n\nEl `assert` no falla nunca (cuando no hay overflow, el resultado es correcto), y el error es "
            "exactamente el overflow para $n\\ge(2^{w/2}-1)^2$.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. (1) El CFA en Z3

    El estado es $(pc,n,r,s,t)$ (más $q$ con el fantasma). `aristas` devuelve la lista
    $(\text{origen},\text{destino},\text{guarda},\text{actualización})$ del CFA; a partir de ella se construyen
    **todas** las demás piezas: la relación de transición $\mathsf{T}$ (con las *frame conditions* y el bucle de los
    nodos terminales), las precondiciones más débiles (4.2) y los dos sistemas de CHCs (sección 5). Así todo sale
    del mismo modelo.
    """)
    return


@app.class_definition
class RaizCFA:
    # [LLM]
    """CFA de la raíz cuadrada entera.

    modo = "bv"  : BitVec de w bits (sin signo)
           "int" : Int en [0, 2^w)  (overflow explícito)
           "sym" : Int con h simbólico, 2^w = h²  (vale para todo w par)
    B    = entero, None (sin assume), "max" = (h-1)² o "max+1".
    fantasma = True añade q (= r²) para linealizar el assert (sólo int/sym).
    """

    def __init__(self, w=None, B="max", modo="bv", fantasma=False):
        assert modo in ("bv", "int", "sym")
        assert not (fantasma and modo == "bv")
        self.w, self.modo, self.fantasma = w, modo, fantasma
        if modo == "sym":
            self.h = Int("h")
            self.M = self.h * self.h
        else:
            assert w % 2 == 0
            self.h = 2 ** (w // 2)
            self.M = 2 ** w
        if B == "max":
            B = (self.h - 1) * (self.h - 1) if modo == "sym" else b_max(w)
        elif B == "max+1":
            B = (self.h - 1) * (self.h - 1) + 1 if modo == "sym" else b_max(w) + 1
        self.B = B
        self.vn = ["n", "r", "s", "t"] + (["q"] if fantasma else [])

    # ------------------------------------------------------------ variables
    def declare(self, k):
        mk = (lambda x: BitVec(x, self.w)) if self.modo == "bv" else Int
        d = {v: mk(f"{v}_{k}") for v in self.vn}
        d["pc"] = Const(f"pc_{k}", Node)
        return d

    def args(self, v):
        """Argumentos de los predicados de los CHCs (todo menos pc)."""
        return [v[x] for x in self.vn]

    def num(self, c):
        return BitVecVal(c, self.w) if self.modo == "bv" else IntVal(c)

    def ule(self, a, b):
        return ULE(a, b) if self.modo == "bv" else a <= b

    def ult(self, a, b):
        return ULT(a, b) if self.modo == "bv" else a < b

    def E(self, x):
        """Valor exacto (2w bits en BitVec)."""
        return ZeroExt(self.w, x) if self.modo == "bv" else x

    def dom(self, v):
        if self.modo == "bv":
            return And(True)
        f = [And(0 <= v[x], v[x] < self.M) for x in ("n", "r", "s", "t")]
        if self.fantasma:
            f.append(v["q"] >= 0)
        if self.modo == "sym":
            f += [self.h >= 2, self.h % 2 == 0]            # h = 2^(w/2) es par
        return And(f)

    def suma(self, a, c):
        """a + c módulo 2^w."""
        if self.modo == "bv":
            return a + c
        return If(a + c >= self.M, a + c - self.M, a + c)

    def ovf(self, s, t2):
        """s + t2 desborda."""
        if self.modo == "bv":
            return Not(BVAddNoOverflow(s, t2, False))
        return s + t2 >= self.M

    def impar(self, x):
        return Extract(0, 0, x) == 1 if self.modo == "bv" else x % 2 == 1

    def assert_ok(self, v):
        """r² ≤ n < (r+1)²  (cuentas exactas; con el fantasma: q ≤ n < q + 2r + 1)."""
        if self.fantasma:
            return And(v["q"] <= v["n"], v["n"] < v["q"] + 2 * v["r"] + 1)
        r, n = self.E(v["r"]), self.E(v["n"])
        if self.modo == "bv":
            return And(ULE(r * r, n), ULT(n, (r + 1) * (r + 1)))
        return And(r * r <= n, n < (r + 1) * (r + 1))

    def guarda_B(self, v):
        if self.B is None:
            return And(True)
        return self.ult(v["n"], self.num(self.B) if isinstance(self.B, int) else self.B)

    # --------------------------------------------------------------- aristas
    def aristas(self, v):
        """Lista de (origen, destino, guarda, actualización)."""
        r, s, t = v["r"], v["s"], v["t"]
        t2 = self.suma(t, self.num(2))
        ini = {"r": self.num(0), "s": self.num(1), "t": self.num(1)}
        paso = {"r": self.suma(r, self.num(1)), "t": t2, "s": s + t2}
        if self.fantasma:
            ini["q"] = IntVal(0)
            paso["q"] = v["q"] + 2 * r + 1
        A = self.assert_ok(v)
        return [
            (INIT, LOOP, self.guarda_B(v), ini),
            (LOOP, BODY, self.ule(s, v["n"]), {}),
            (LOOP, EXIT, Not(self.ule(s, v["n"])), {}),
            (BODY, ERR_OVF, self.ovf(s, t2), {}),
            (BODY, LOOP, Not(self.ovf(s, t2)), paso),
            (EXIT, STOP, A, {}),
            (EXIT, ERR_A, Not(A), {}),
        ]

    def siguiente(self, v, upd):
        return [upd.get(x, v[x]) for x in self.vn]

    def trans(self, v, u):
        casos = []
        for src, dst, g, upd in self.aristas(v):
            casos.append(And(v["pc"] == src, g, u["pc"] == dst,
                             *[a == b for a, b in zip(self.args(u), self.siguiente(v, upd))]))
        casos.append(And(Or(v["pc"] == STOP, v["pc"] == ERR_OVF, v["pc"] == ERR_A),
                         u["pc"] == v["pc"], *[u[x] == v[x] for x in self.vn]))
        return And(self.dom(v), self.dom(u), Or(casos))

    def init(self, v):
        return And(v["pc"] == INIT, self.dom(v))

    def error(self, v):
        return Or(v["pc"] == ERR_OVF, v["pc"] == ERR_A)

    def error_ovf(self, v):
        return v["pc"] == ERR_OVF

    def error_assert(self, v):
        return v["pc"] == ERR_A

    def terminal(self, v):
        return Or(v["pc"] == STOP, v["pc"] == ERR_OVF, v["pc"] == ERR_A)

    # ------------------------------------------------------------ utilidades
    def value(self, m, v):
        def g(x):
            e = m.eval(v[x], model_completion=True)
            return e.as_long()
        return (str(m.eval(v["pc"], model_completion=True)),) + tuple(g(x) for x in self.vn)

    def solver(self, timeout_ms=None):
        S = Solver()
        if timeout_ms:
            S.set("timeout", int(timeout_ms))
        return S

    @staticmethod
    def veredicto(r):
        return True if r == unsat else (False if r == sat else None)

    def bmc(self, bad, K, extra=None, timeout_ms=None):
        S = self.solver(timeout_ms)
        st = [self.declare(0)]
        S.add(self.init(st[0]))
        if extra is not None:
            S.add(extra(st[0]))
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

    def check_inductive(self, inv, prop, timeout_ms=None):
        """Init → Inv,  Inv ∧ T → Inv',  Inv → Prop."""
        a, b = self.declare("a"), self.declare("b")
        res = {}
        for name, f in [("Init → Inv", And(self.init(a), Not(inv(a)))),
                        ("Inv ∧ T → Inv'", And(inv(a), self.trans(a, b), Not(inv(b)))),
                        ("Inv → Prop", And(self.dom(a), inv(a), Not(prop(a))))]:
            S = self.solver(timeout_ms)
            S.add(f)
            res[name] = self.veredicto(S.check())
        return res

    # ----------------------------------------------------------- invariantes
    def inv_ciclo(self, v):
        """t = 2r+1 ∧ s = (r+1)² ∧ r² ≤ n  (cuentas exactas)."""
        E = self.E
        r, s, t, n = E(v["r"]), E(v["s"]), E(v["t"]), E(v["n"])
        if self.modo == "bv":
            f = [t == 2 * r + 1, s == (r + 1) * (r + 1), ULE(r * r, n)]
        else:
            f = [t == 2 * r + 1, s == (r + 1) * (r + 1), r * r <= n]
        if self.fantasma:
            f.append(v["q"] == v["r"] * v["r"])
        return And(f)

    def inv(self, v):
        """Invariante por nodo (para B ≤ B_max)."""
        pc = v["pc"]
        I = And(self.guarda_B(v), self.inv_ciclo(v))
        return And(Not(self.error(v)), Or(
            pc == INIT,
            And(pc == LOOP, I),
            And(pc == BODY, I, self.ule(v["s"], v["n"])),
            And(pc == EXIT, I, Not(self.ule(v["s"], v["n"]))),
            And(pc == STOP, self.assert_ok(v))))


@app.function
def crosscheck(M, ns):
    # [LLM]
    """Compara, para cada n, la traza de BMC (n fijado) con la del simulador.  Devuelve los fallos."""
    K = 2 * 2 ** (M.w // 2) + 5
    S = Solver()
    st = [M.declare(k) for k in range(K + 1)]
    S.add(M.init(st[0]))
    for k in range(K):
        S.add(M.trans(st[k], st[k + 1]))
    bad = []
    for n in ns:
        sim = simular(n, M.w, M.B)
        if S.check(st[0]["n"] == M.num(n)) != sat:
            if len(sim) != 1:                          # sólo puede bloquear el assume
                bad.append(n)
            continue
        m = S.model()
        z = [M.value(m, x) for x in st]
        ok = len(sim) <= K + 1
        for k, (pc, r, s, t) in enumerate(sim[1:], 1):
            ok = ok and (pc, r, s, t) == (z[k][0],) + z[k][2:5]
        ok = ok and all(x == z[len(sim) - 1] for x in z[len(sim):])
        if not ok:
            bad.append(n)
    return bad


@app.function
def tabla_traza(tr, nombres=("pc", "n", "r", "s", "t")):
    # [LLM]
    filas = [f"| {k} | `{v[0]}` | " + " | ".join(str(x) for x in v[1:len(nombres)]) + " |"
             for k, v in enumerate(tr)]
    return ("| paso | " + " | ".join(nombres) + " |\n|---|" + "---|" * len(nombres) + "\n"
            + "\n".join(filas))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.1 Comprobación frente al simulador

    El programa es determinista: fijado $n$, BMC no tiene elección y su traza tiene que ser la del simulador
    (nodos y valores, incluido el error). Se desarrolla $\mathsf{T}$ una vez y se prueba cada $n$ con suposiciones.
    """)
    return


@app.cell
def _():
    # [LLM]
    _rng = random.Random(0)
    _out = []
    for _modo, _f in [("bv", False), ("int", False), ("int", True)]:
        for _B in (None, "max", "max+1"):
            _M = RaizCFA(4, _B, _modo, _f)
            _bad = crosscheck(_M, range(16))
            _out.append(f"* {'✅' if not _bad else '❌'} {_modo}{' + q' if _f else ''}, w=4, B={_M.B}: todos los n (16)")
        _M = RaizCFA(8, None, _modo, _f)
        _bad = crosscheck(_M, _rng.sample(range(256), 40))
        _out.append(f"* {'✅' if not _bad else '❌'} {_modo}{' + q' if _f else ''}, w=8, sin assume: 40 n aleatorios")
    mo.md("\n".join(_out))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.2 *Weakest pre-condition* de cada nodo

    $\mathsf{wp}(\text{nodo})$ es la condición, a la entrada del nodo, que garantiza que **nunca** se llega a un error.
    Para un nodo con aristas $(g_i,\ \text{destino}_i,\ \text{act}_i)$:
    $\ \mathsf{wp}(\text{nodo})=\bigwedge_i\big(g_i\to\mathsf{wp}(\text{destino}_i)[\text{act}_i]\big)$.

    | nodo | wp |
    |---|---|
    | `stop` | $\top$ |
    | `error_ovf`, `error_assert` | $\bot$ |
    | `exit` | $r^2\le n<(r+1)^2$ |
    | `body` | $\neg\mathsf{ovf}(s,t+2)\wedge\mathsf{wp}(\texttt{loop})[r,t,s:=r+1,t+2,s+t+2]$ |
    | `loop` | $(s\le n\to\mathsf{wp}(\texttt{body}))\wedge(s>n\to\mathsf{wp}(\texttt{exit}))$ |
    | `init` | $n<B\to\mathsf{wp}(\texttt{loop})[r,s,t:=0,1,1]$ |

    `loop` y `body` dependen uno del otro (el ciclo), así que su wp es un **punto fijo**. En la práctica se sustituye
    $\mathsf{wp}(\texttt{loop})$ por un **invariante de ciclo**

    $$I\equiv n<B\ \wedge\ t=2r+1\ \wedge\ s=(r+1)^2\ \wedge\ r^2\le n$$

    y se comprueban las **condiciones de verificación**: en cada nodo, su anotación implica su wp calculada con las
    anotaciones de los sucesores ($I$ en `loop`, $I\wedge s\le n$ en `body`, $I\wedge s>n$ en `exit`, $\top$ en
    `init`). La única condición no trivial es la de `body`: con $s=(r+1)^2\le n<B$ el nuevo valor $(r+2)^2$ tiene
    que caber en $w$ bits, y eso es exactamente lo que fija el mayor $B$.

    **wp exacta en `init`.** Desarrollando el ciclo, desde `init` se llega al error sse $(\lfloor\sqrt n\rfloor+1)^2\ge2^w$, es decir
    $$\mathsf{wp}(\texttt{init})\equiv n<B\to n<(2^{w/2}-1)^2.$$
    """)
    return


@app.function
def wp_nodo(M, nodo, Q, v):
    # [LLM]
    """wp(nodo) = ⋀ sobre sus aristas (guarda → Q[destino](siguiente)).
    Q: dict nombre de nodo → función (lista de valores) ↦ fórmula."""
    f = []
    for src, dst, g, upd in M.aristas(v):
        if str(src) == nodo:
            f.append(Implies(g, Q[str(dst)](M.siguiente(v, upd))))
    return And(f)


@app.function
def Q_desde_inv(M):
    # [LLM]
    """Postcondiciones: stop ↦ ⊤, errores ↦ ⊥, loop/body/exit ↦ invariante I (y la guarda)."""
    g = M.declare("q")

    def con(f):
        return lambda vals: substitute(f, list(zip(M.args(g), vals)))
    I = And(M.guarda_B(g), M.inv_ciclo(g))
    return {"stop": lambda vals: And(True), "error_ovf": lambda vals: And(False),
            "error_assert": lambda vals: And(False),
            "loop": con(I), "body": con(And(I, M.ule(g["s"], g["n"]))),
            "exit": con(And(I, Not(M.ule(g["s"], g["n"]))))}


@app.function
def condiciones_verificacion(M, timeout_ms=60_000):
    # [LLM]
    """Para cada nodo: P_nodo ⇒ wp(nodo) con las postcondiciones de Q_desde_inv (y ⊤ ⇒ wp(init))."""
    Q = Q_desde_inv(M)
    v = M.declare("v")
    pre = {"init": And(True), **{k: Q[k](M.args(v)) for k in ("loop", "body", "exit")}}
    res = {}
    for nodo in ("init", "loop", "body", "exit"):
        S = Solver()
        S.set("timeout", timeout_ms)
        S.add(M.dom(v), pre[nodo], Not(wp_nodo(M, nodo, Q, v)))
        r = S.check()
        res[nodo] = True if r == unsat else (False if r == sat else None)
    return res


@app.cell
def _(W_MAIN):
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    _filas = []
    for _nombre, _M in [(f"BitVec, w={W_MAIN}, B=B_max", RaizCFA(W_MAIN, "max", "bv")),
                        (f"Int, w={W_MAIN}, B=B_max", RaizCFA(W_MAIN, "max", "int")),
                        ("simbólico (todo w), B=B_max", RaizCFA(None, "max", "sym")),
                        (f"BitVec, w={W_MAIN}, B=B_max+1 (control)", RaizCFA(W_MAIN, "max+1", "bv"))]:
        _t = time.time()
        _r = condiciones_verificacion(_M)
        _filas.append(f"| {_nombre} | " + " | ".join(_sym[x] for x in _r.values()) + f" | {time.time() - _t:.2f} |")
    # wp exacta en init, con el simulador (sin assume)
    _ok = all((simular(_n, W_MAIN)[-1][0] != "error_ovf") == (_n < b_max(W_MAIN)) for _n in range(2 ** W_MAIN))
    mo.md("| modelo | init | loop | body | exit | tiempo (s) |\n|---|---|---|---|---|---|\n" + "\n".join(_filas)
          + f"\n\nCon $B=B_{{\\max}}+1$ falla precisamente la condición de `body` (el overflow). "
            f"wp exacta en `init` ($n$ es seguro sse $n<(2^{{w/2}}-1)^2$), comprobada con el simulador para los "
            f"{2 ** W_MAIN} valores de $n$ con w={W_MAIN}: {'✅' if _ok else '❌'}")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. (2) Los dos sistemas de CHCs

    Con $v=(n,r,s,t)$, un predicado desconocido por nodo no terminal (`Loop`, `Body`, `Exit`). Las cláusulas se
    generan a partir de las aristas del CFA (`clausulas`), cada una con el dominio de las variables en `Int`.

    **Orientado a las postcondiciones** (hacia delante: $P_\text{nodo}$ ⊇ estados alcanzables en el nodo):

    $$\begin{array}{ll}
    n<B\to\mathsf{Loop}(n,0,1,1) &
    \mathsf{Loop}(v)\wedge s\le n\to\mathsf{Body}(v)\qquad
    \mathsf{Loop}(v)\wedge s>n\to\mathsf{Exit}(v)\\
    \mathsf{Body}(v)\wedge\neg\mathsf{ovf}\to\mathsf{Loop}(n,r+1,s+t+2,t+2) &
    \mathsf{Body}(v)\wedge\mathsf{ovf}\to\bot\qquad\mathsf{Exit}(v)\wedge\neg A(v)\to\bot
    \end{array}$$

    **Orientado a las precondiciones** (hacia atrás: $W_\text{nodo}$ ⊇ estados desde los que **se alcanza** el error):

    $$\begin{array}{ll}
    \mathsf{ovf}\to W_\mathsf{Body}(v) &
    \neg\mathsf{ovf}\wedge W_\mathsf{Loop}(n,r+1,s+t+2,t+2)\to W_\mathsf{Body}(v)\\
    s\le n\wedge W_\mathsf{Body}(v)\to W_\mathsf{Loop}(v) &
    s>n\wedge W_\mathsf{Exit}(v)\to W_\mathsf{Loop}(v)\qquad\neg A(v)\to W_\mathsf{Exit}(v)\\
    n<B\wedge W_\mathsf{Loop}(n,0,1,1)\to\bot
    \end{array}$$

    Una solución del sistema hacia delante da un **invariante** por nodo; una del sistema hacia atrás da, negada,
    una **precondición segura** por nodo ($\neg W_\text{nodo}\Rightarrow\mathsf{wp}(\text{nodo})$) que contiene los
    estados iniciales. `sat` = seguro, `unsat` = inseguro.

    Detalles técnicos: Spacer se usa **sin *inlining***
    (`fp.xform.inline_eager/inline_linear = False`); con él a veces devuelve soluciones con $\exists$ y, en `Int`
    directo, no termina. `validar` comprueba la solución contra **todas** las cláusulas con un `Solver()` nuevo.
    """)
    return


@app.function
def constantes(f):
    # [LLM]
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


@app.function
def ranking(M, v):
    # [LLM]
    """V = n − s + 1, como entero (con signo; w+2 bits en BitVec)."""
    if M.modo == "bv":
        return ZeroExt(2, v["n"]) - ZeroExt(2, v["s"]) + 1
    return v["n"] - v["s"] + 1


@app.function
def clausulas(M, sentido, consulta, P, con_ranking=False):
    # [LLM]
    """Cláusulas (fórmulas sin cuantificar) del sistema de CHCs.

    sentido = "post" (hacia delante: P[nodo] = estados alcanzables)
            | "pre"  (hacia atrás:   P[nodo] = estados desde los que se alcanza el error)
    P[nombre] es una función que recibe la lista de argumentos y devuelve una fórmula
    (la aplicación de un predicado desconocido o, para validar, la solución).
    """
    v = M.declare("c")
    obj = OBJETIVO[consulta]
    out = []
    for src, dst, g, upd in M.aristas(v):
        src, dst = str(src), str(dst)
        x, x2 = M.args(v), M.siguiente(v, upd)
        u = dict(zip(M.vn, x2))
        dom2 = M.dom({**v, **u})
        if sentido == "post":
            cuerpo = [M.dom(v), g] + ([P[NOMBRE[src]](x)] if src != "init" else [])
            if dst in NOMBRE:
                out.append((f"{NOMBRE.get(src, 'init')} → {NOMBRE[dst]}",
                            Implies(And(cuerpo + [dom2]), P[NOMBRE[dst]](x2))))
            elif dst in obj:
                out.append((f"{NOMBRE[src]} → {dst} (consulta)", Implies(And(cuerpo), False)))
        else:
            if src == "init":
                out.append(("init (consulta)",
                            Implies(And(M.dom(v), g, dom2, P[NOMBRE[dst]](x2)), False)))
            elif dst in obj:
                out.append((f"{dst} ⇒ {NOMBRE[src]}", Implies(And(M.dom(v), g), P[NOMBRE[src]](x))))
            elif dst in NOMBRE:
                out.append((f"{NOMBRE[dst]} ⇒ {NOMBRE[src]}",
                            Implies(And(M.dom(v), g, dom2, P[NOMBRE[dst]](x2)), P[NOMBRE[src]](x))))
    if con_ranking:
        assert sentido == "post"
        for src, dst, g, upd in M.aristas(v):
            if (str(src), str(dst)) == ("body", "loop"):
                x2 = M.siguiente(v, upd)
                u = {**v, **dict(zip(M.vn, x2))}
                V, V2 = ranking(M, v), ranking(M, u)
                out.append(("ranking: V ≥ 1 en Body",
                            Implies(And(M.dom(v), P["Body"](M.args(v)), Not(V >= 1)), False)))
                out.append(("ranking: V' < V en Body → Loop",
                            Implies(And(M.dom(v), P["Body"](M.args(v)), g, Not(V2 < V)), False)))
    return out


@app.function
def predicados(M):
    # [LLM]
    sorts = [M.declare("c")[x].sort() for x in M.vn]
    return {n: Function(n, *sorts, BoolSort()) for n in NODOS}


@app.function
def interpretacion(m, P, xs):
    # [LLM]
    fi = m[P]
    if fi is None:
        return BoolVal(False)
    f = substitute_vars(fi.else_value(), *xs)
    if tiene_cuantificador(f):                       # Spacer puede devolver ∃: se intenta eliminarlos
        for tac in (TryFor(Then("qe", "simplify"), 5000), Then("qe-light", "simplify")):
            try:
                g = tac(f).as_expr()
            except Exception:
                continue
            if not tiene_cuantificador(g):
                return simplify(g)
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
def resolver(M, sentido, consulta, timeout_s=60, con_ranking=False):
    # [LLM]
    """Resuelve el sistema con Spacer.  Devuelve dict con resultado, tiempo, solución, motivo."""
    F = predicados(M)
    P = {n: (lambda f: (lambda a: f(*a)))(f) for n, f in F.items()}
    cl = clausulas(M, sentido, consulta, P, con_ranking)
    S = SolverFor("HORN")
    S.set("fp.engine", "spacer")
    # sin "inlining" Spacer no devuelve soluciones con ∃ (y en Int directo, resuelve más casos)
    S.set("fp.xform.inline_eager", False)
    S.set("fp.xform.inline_linear", False)
    S.set("timeout", int(timeout_s * 1000))
    for _, c in cl:
        vs = sorted(constantes(c), key=str)
        S.add(ForAll(vs, c) if vs else c)
    t = time.time()
    try:
        r = S.check()
    except Exception as e:                                  # p. ej. aritmética no lineal
        return {"res": "error", "tiempo": time.time() - t, "motivo": str(e)[:200]}
    dt = time.time() - t
    out = {"res": str(r), "tiempo": dt}
    if r == sat:
        g = M.declare("g")
        out["sol"] = {n: interpretacion(S.model(), f, M.args(g)) for n, f in F.items()}
    elif r != unsat:
        out["motivo"] = S.reason_unknown()[:200]
    return out


@app.function
def validar(M, sentido, consulta, sol, con_ranking=False, timeout_ms=60_000):
    # [LLM]
    """Comprueba, con un Solver nuevo, que la solución satisface todas las cláusulas."""
    g = M.declare("g")
    P = {n: (lambda f: (lambda a: substitute(f, list(zip(M.args(g), a)))))(sol[n]) for n in NODOS}
    res = {}
    for nombre, c in clausulas(M, sentido, consulta, P, con_ranking):
        S = Solver()
        S.set("timeout", timeout_ms)
        S.add(Not(c))
        r = S.check()
        res[nombre] = True if r == unsat else (False if r == sat else None)
    return res


@app.cell
def _(W_MAIN):
    # [LLM] las cláusulas, generadas (Int + q, w = W_MAIN)
    _M = RaizCFA(W_MAIN, "max", "int", True)
    _M.dom = lambda v: BoolVal(True)        # sólo para mostrarlas: sin las restricciones de dominio
    _F = predicados(_M)
    _P = {_n: (lambda f: (lambda a: f(*a)))(_f) for _n, _f in _F.items()}
    _txt = []
    for _s in ("post", "pre"):
        _txt.append(f"**{'Postcondiciones' if _s == 'post' else 'Precondiciones'}** ({_s}):\n\n```")
        for _nom, _c in clausulas(_M, _s, "ambos", _P):
            _txt.append(f"[{_nom}]\n  " + str(_c).replace("_c", "").replace("\n", " ").replace("  ", " "))
        _txt.append("```")
    mo.md("Sin las restricciones de dominio $0\\le x<2^w$ (que también llevan):\n\n" + "\n".join(_txt))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.1 Las soluciones (w = `W_MAIN`, `Int + q`, $B=B_{\max}$)
    """)
    return


@app.cell
def _(TIMEOUT_S, W_MAIN):
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    MQ = RaizCFA(W_MAIN, "max", "int", True)
    sol_post = resolver(MQ, "post", "ambos", TIMEOUT_S)
    sol_pre = resolver(MQ, "pre", "ambos", TIMEOUT_S)
    _g = MQ.declare("g")
    _I = And(MQ.guarda_B(_g), MQ.inv_ciclo(_g))
    def _impl(a, b):
        _S = Solver()
        _S.add(MQ.dom(_g), a, Not(b))
        return _S.check() == unsat
    _out = []
    for _nom, _sen, _r in [("postcondiciones", "post", sol_post), ("precondiciones", "pre", sol_pre)]:
        _out.append(f"**{_nom}**: {_r['res']} en {_r['tiempo']:.2f} s")
        if _r["res"] == "sat":
            _v = validar(MQ, _sen, "ambos", _r["sol"])
            _out.append(f"* validación independiente de las {len(_v)} cláusulas: "
                        + ("✅" if all(x is True for x in _v.values()) else "❌"))
            for _p in NODOS:
                _f = _r["sol"][_p] if _sen == "post" else Not(_r["sol"][_p])
                _out.append(f"* {'' if _sen == 'post' else '¬W_'}{_p}(v) ≡ `{simplify(_f)}`")
    _out.append(f"\n* El invariante $I$ de 4.2 implica la solución `Loop` (hacia delante): {_sym[_impl(_I, sol_post['sol']['Loop'])]}; "
                f"$I$ implica ¬W_Loop (hacia atrás): {_sym[_impl(_I, Not(sol_pre['sol']['Loop']))]}.")
    mo.md("\n".join(_out))
    return (MQ,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Las soluciones de Spacer **no** son el invariante "algebraico" $s=(r+1)^2$: son cotas **lineales** (como
    $t\le c$ o $s+t\le c$, con constantes que dependen de $w$) suficientes para excluir el error con este $B$
    concreto. Las dos son más débiles que $I$ (todo estado de $I$ las cumple). Por eso Spacer funciona con $w$
    fijo pero no puede probar el caso general: una familia de cotas lineales distinta para cada $w$ no se
    generaliza, y $s=(r+1)^2$ no es expresable en aritmética lineal.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.2 Límites: todas las combinaciones para $w$ creciente

    Para cada codificación, cada sistema y $B\in\{B_{\max},\ B_{\max}+1\}$ (con $B_{\max}+1$ se pregunta por el
    overflow), $w=4,6,8,\dots,24$ con un límite de 30 s. En cuanto una combinación falla (`unknown` o
    resultado inesperado) no se prueban $w$ mayores (—). Toda solución `sat` se valida. La tabla se lee de
    `bench_ex2.json`; el botón la recalcula (varios minutos).
    """)
    return


@app.function
def bench_chc(ws=(4, 6, 8, 10, 12, 16, 24), timeout_s=30, log=None):
    # [LLM]
    """Spacer sobre los dos sistemas, las tres codificaciones y B = B_max ("ambos" errores) y
    B = B_max + 1 (overflow).  Al primer fallo de una combinación no se prueban w mayores."""
    rows = []
    for cod, (modo, fan) in CODIFICACIONES.items():
        for sentido in ("post", "pre"):
            for B, consulta in (("max", "ambos"), ("max+1", "ovf")):
                parado = False
                for w in ws:
                    row = {"codificacion": cod, "sentido": sentido, "B": B, "w": w}
                    if parado:
                        row["res"] = "—"
                    else:
                        M = RaizCFA(w, B, modo, fan)
                        r = resolver(M, sentido, consulta, timeout_s)
                        row["res"], row["tiempo"] = r["res"], round(r["tiempo"], 2)
                        esperado = "sat" if B == "max" else "unsat"
                        if r["res"] == "sat":
                            v = validar(M, sentido, consulta, r["sol"], timeout_ms=timeout_s * 1000)
                            row["validada"] = all(x is True for x in v.values())
                        if r["res"] != esperado:
                            parado = True
                    rows.append(row)
                    if log:
                        log(row)
    return rows


@app.cell
def _():
    bench_btn = mo.ui.run_button(label="Recalcular la tabla de límites (varios minutos)")
    bench_btn
    return (bench_btn,)


@app.cell
def _(bench_btn):
    # [LLM]
    _path = (mo.notebook_dir() or Path(".")) / "bench_ex2.json"
    if bench_btn.value:
        bench = bench_chc()
        _path.write_text(json.dumps(bench, indent=1, ensure_ascii=False))
    elif _path.exists():
        bench = json.loads(_path.read_text())
    else:
        bench = None
    if bench:
        _ws = sorted({r["w"] for r in bench})
        _claves = []
        for r in bench:
            k = (r["codificacion"], r["sentido"], r["B"])
            if k not in _claves:
                _claves.append(k)
        def _celda(r):
            if r["res"] == "—":
                return "—"
            esperado = "sat" if r["B"] == "max" else "unsat"
            icono = "✅" if r["res"] == esperado and r.get("validada", True) else ("⏱" if r["res"] == "unknown" else "❌")
            return f"{icono} {r['res']} {r['tiempo']}s"
        _filas = []
        for k in _claves:
            _rs = {r["w"]: r for r in bench if (r["codificacion"], r["sentido"], r["B"]) == k}
            _filas.append(f"| {k[0]} | {k[1]} | {'B_max' if k[2] == 'max' else 'B_max+1'} | "
                          + " | ".join(_celda(_rs[w]) for w in _ws) + " |")
        _tbl = mo.md("| codificación | sistema | B | " + " | ".join(f"w={w}" for w in _ws) + " |\n|---|---|---|"
                     + "---|" * len(_ws) + "\n" + "\n".join(_filas))
    else:
        _tbl = mo.md("*(sin resultados: pulsa el botón)*")
    _tbl
    return (bench,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Límites encontrados** (mayor $w$ resuelto en 30 s; seguro = $B_{\max}$, inseguro = $B_{\max}+1$):

    | codificación | hacia delante, seguro | hacia delante, inseguro | hacia atrás, seguro | hacia atrás, inseguro |
    |---|---|---|---|---|
    | `BitVec` | 4 | 6 | 8 | 10 |
    | `Int` | 6 | 12 | 10 | 10 |
    | `Int + q` | 8 | 12 | 10 | 10 |

    * **Ningún caso seguro pasa de $w=10$.** Para probar la seguridad Spacer necesita un invariante del ciclo, y el
      verdadero ($s=(r+1)^2$) no es lineal: lo sustituye por cotas lineales con constantes que dependen de $w$
      (5.1), y cuantas más vueltas puede dar el ciclo ($\approx2^{w/2}$), más lemas necesita.
    * **`BitVec` es la peor codificación**: Spacer reduce los vectores de bits a lógica proposicional
      (*bit-blasting*), con multiplicadores de $2w$ bits para el `assert`. Hacia delante sólo llega a $w=4$.
    * **Hacia atrás funciona mejor que hacia delante** en el caso seguro (8 frente a 4 en `BitVec`, 10 frente a 6
      en `Int`): el conjunto de estados desde los que se llega al error se describe con cotas sencillas cerca del
      final del ciclo.
    * **La no linealidad.** En `Int` directo el `assert` tiene $r^2$ y $(r+1)^2$; Spacer los maneja porque con $w$
      fijo las variables están acotadas, pero le cuesta. Con el **fantasma $q$** (todo lineal) el sistema hacia
      delante llega más lejos (8 frente a 6); hacia atrás no cambia, porque allí el cuello de botella es el overflow,
      que sigue necesitando relacionar $s$ con $t$ (otra vez cuadrático).
    * **El caso inseguro** es más fácil hacia delante en `Int` (hasta $w=12$): basta con encontrar **una**
      ejecución, aunque tenga unas $2^{w/2}$ vueltas.

    En resumen: Spacer verifica el programa para $w$ concretos y pequeños, pero **no** sirve para el resultado
    general en $w$, que necesita el invariante no lineal $s=(r+1)^2$. Eso se hace en la sección 6 con Z3 y
    aritmética no lineal.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. (3) El mayor $B$ seguro

    Sea $h=2^{w/2}$ ($2^w=h^2$). Los valores de $s$ crecen, así que el mayor que se calcula es el último,
    $(\lfloor\sqrt n\rfloor+1)^2$; no hay overflow sse $\lfloor\sqrt n\rfloor+1<h$, es decir $\lfloor\sqrt n\rfloor\le h-2$.
    Eso tiene que valer para **todo** $n<B$; el mayor es $n=B-1$, así que

    $$B_{\max}=(h-1)^2=(2^{w/2}-1)^2=2^w-2^{w/2+1}+1.$$

    Con $B_{\max}+1$ se permite $n=(h-1)^2$, para el que $\lfloor\sqrt n\rfloor=h-1$ y el último $s$ es $h^2=2^w$: overflow.

    ### 6.1 Búsqueda del mayor $B$ con el solver

    Búsqueda binaria de $B$ con BMC. El BMC es **completo** aquí porque toda ejecución termina en a lo sumo $L$
    pasos (la cota de la sección 7), así que "BMC hasta $L$ sin error" es una prueba de seguridad.
    """)
    return


@app.function
def seguro_bmc(w, B, K, timeout_ms=None):
    # [LLM]
    M = RaizCFA(w, B, "bv")
    k, _ = M.bmc(M.error_ovf, K, timeout_ms=timeout_ms)
    return k is None


@app.function
def buscar_B(w, timeout_ms=None):
    # [LLM]
    """Búsqueda binaria del mayor B seguro (BMC hasta la cota de terminación, que es completa)."""
    K = max(len(simular(n, w)) - 1 for n in range(2 ** w))
    lo, hi, pasos = 1, 2 ** w - 1, 0                       # lo seguro, hi inseguro (B = 2^w - 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        pasos += 1
        if seguro_bmc(w, mid, K, timeout_ms):
            lo = mid
        else:
            hi = mid
    return lo, pasos, K


@app.cell
def _():
    # [LLM]
    _filas = []
    for _w in (4, 6, 8):
        _t = time.time()
        _B, _pasos, _K = buscar_B(_w)
        _filas.append(f"| {_w} | {_K} | {_pasos} | {_B} | {b_max(_w)} | {'✅' if _B == b_max(_w) else '❌'} | {time.time() - _t:.2f} |")
    mo.md("| w | cota L | pasos de la búsqueda | mayor B (solver) | (2^(w/2)−1)² | coinciden | tiempo (s) |\n"
          "|---|---|---|---|---|---|---|\n" + "\n".join(_filas)
          + "\n\n(Con w = 10 también coincide, 961, pero tarda unos 40 s.)")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.2 Seguro con $B_{\max}$: invariante inductivo

    El invariante por nodo `inv` ($I$ en `loop`, $I\wedge s\le n$ en `body`, $I\wedge s>n$ en `exit`, el `assert` en
    `stop`, nunca un error) con **cuentas exactas** (en `BitVec`, en $2w$ bits). Se comprueba
    $\mathsf{Init}\Rightarrow\mathsf{Inv}$, $\mathsf{Inv}\wedge\mathsf{T}\Rightarrow\mathsf{Inv}'$ y
    $\mathsf{Inv}\Rightarrow\neg\mathsf{Error}$ (las dos clases de error).

    * **`BitVec`** para varios $w$: los multiplicadores de $2w$ bits hacen que el coste crezca deprisa;
    * **`Int`** para los mismos $w$: instantáneo;
    * **simbólico**: $h$ variable (par, $\ge2$), $2^w=h^2$, $B=(h-1)^2$: **una sola prueba para todo $w$**, con la
      aritmética no lineal de Z3 (también con el fantasma $q$);
    * **control**: con $B_{\max}+1$ el paso inductivo **falla**.
    """)
    return


@app.cell
def _(W_MAIN):
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    def _fila(nombre, M):
        _t = time.time()
        _r = M.check_inductive(M.inv, lambda v: Not(M.error(v)), 60_000)
        return f"| {nombre} | " + " | ".join(_sym[x] for x in _r.values()) + f" | {time.time() - _t:.2f} |"
    _filas = [_fila(f"BitVec, w={_w}", RaizCFA(_w, "max", "bv")) for _w in (4, 8, 12, 16, 20)]
    _filas += [_fila(f"Int, w={_w}", RaizCFA(_w, "max", "int")) for _w in (8, 16, 32, 64)]
    _filas += [_fila("simbólico (todo w)", RaizCFA(None, "max", "sym")),
               _fila("simbólico + q (todo w)", RaizCFA(None, "max", "sym", True)),
               _fila(f"control: BitVec, w={W_MAIN}, B_max+1", RaizCFA(W_MAIN, "max+1", "bv")),
               _fila("control: simbólico, B_max+1", RaizCFA(None, "max+1", "sym"))]
    mo.md("| modelo | Init → Inv | Inv ∧ T → Inv' | Inv → ¬Error | tiempo (s) |\n|---|---|---|---|---|\n" + "\n".join(_filas))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.3 Inseguro con $B_{\max}+1$

    **Para $w$ concreto (BMC).** Con $B=B_{\max}+1$, BMC encuentra el overflow; la única entrada que lo provoca es
    $n=B_{\max}=(h-1)^2$, tras $h-2$ vueltas completas del ciclo. La traza se valida con el simulador.
    """)
    return


@app.cell
def _():
    # [LLM]
    _filas = []
    for _w in (4, 6, 8, 10):
        _M = RaizCFA(_w, "max+1", "bv")
        _t = time.time()
        _k, _tr = _M.bmc(_M.error_ovf, 2 * 2 ** (_w // 2) + 2)
        _sim = simular(_tr[0][1], _w, _M.B)
        _ok = [x[0] for x in _sim] == [x[0] for x in _tr] and _sim[-1][0] == "error_ovf"
        _filas.append(f"| {_w} | {_tr[0][1]} | {b_max(_w)} | {_k} | {'✅' if _ok else '❌'} | {time.time() - _t:.2f} |")
    _M6 = RaizCFA(6, "max+1", "bv")
    _k6, _tr6 = _M6.bmc(_M6.error_ovf, 20)
    mo.vstack([
        mo.md("| w | n de la traza | B_max | longitud | validada por el simulador | tiempo (s) |\n|---|---|---|---|---|---|\n"
              + "\n".join(_filas)),
        mo.md("**Traza de error con w = 6, B = 50** (el último `body` calcula $s=49+15=64=2^6$):\n\n" + tabla_traza(_tr6)),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Para todo $w$ (alcanzabilidad simbólica).** El programa es determinista. Sea $\text{estado}(k)$ el estado de
    `loop` tras $k$ vueltas con $n=(h-1)^2$: $r=k$, $s=(k+1)^2$, $t=2k+1$. Con $h$ y $k$ simbólicos, Z3 prueba:

    1. `init` lleva a $\text{estado}(0)$ (la guarda $n<B_{\max}+1$ se cumple);
    2. en $\text{estado}(k)$, con $0\le k\le h-2$, se entra en `body` ($(k+1)^2\le(h-1)^2$);
    3. para $0\le k<h-2$, `body` lleva de $\text{estado}(k)$ a $\text{estado}(k+1)$ **sin** overflow;
    4. en $\text{estado}(h-2)$, `body` calcula $(h-1)^2+(2h-1)=h^2=2^w$: **overflow**.

    Por inducción sobre $k$, la ejecución con $n=(h-1)^2$ llega al error para **todo** $w$.
    """)
    return


@app.function
def estado(M, k):
    # [LLM]
    """Estado de 'loop' tras k vueltas con n = (h-1)²."""
    h = M.h
    d = {"n": (h - 1) * (h - 1), "r": k, "s": (k + 1) * (k + 1), "t": 2 * k + 1}
    if M.fantasma:
        d["q"] = k * k
    return d


@app.function
def inseguridad_simbolica(timeout_ms=60_000):
    # [LLM]
    """Con B = (h-1)²+1 y n = (h-1)² (para todo h ≥ 2):
       (i) init → estado(0);  (ii) loop → body en estado(k), 0 ≤ k ≤ h-2;
       (iii) body → loop lleva de estado(k) a estado(k+1) sin overflow, 0 ≤ k < h-2;
       (iv) en estado(h-2) el cuerpo desborda."""
    M = RaizCFA(None, "max+1", "sym")
    h, k = M.h, Int("k")
    res = {}

    def valido(nombre, hip, concl):
        S = Solver()
        S.set("timeout", timeout_ms)
        S.add(h >= 2, h % 2 == 0, hip, Not(concl))
        r = S.check()
        res[nombre] = True if r == unsat else (False if r == sat else None)

    def arista(src, dst, v):
        for a, b, g, upd in M.aristas(v):
            if (str(a), str(b)) == (src, dst):
                return g, dict(zip(M.vn, M.siguiente(v, upd)))

    n0 = (h - 1) * (h - 1)
    g, u = arista("init", "loop", {"n": n0, "r": 0, "s": 0, "t": 0})
    e0 = estado(M, 0)
    valido("(i) init → loop llega a estado(0)", And(True),
           And(g, *[u[x] == e0[x] for x in M.vn], M.dom({**u, "pc": None})))
    ek = estado(M, k)
    g, _ = arista("loop", "body", ek)
    valido("(ii) loop → body en estado(k), 0 ≤ k ≤ h−2", And(0 <= k, k <= h - 2), g)
    g, u = arista("body", "loop", ek)
    ek1 = estado(M, k + 1)
    valido("(iii) body → loop: estado(k) ↦ estado(k+1), 0 ≤ k < h−2", And(0 <= k, k < h - 2),
           And(g, *[u[x] == ek1[x] for x in M.vn], M.dom({**u, "pc": None})))
    g, _ = arista("body", "error_ovf", estado(M, h - 2))
    valido("(iv) body → error_ovf en estado(h−2)", And(True), g)
    return res


@app.cell
def _():
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    mo.md("\n".join(f"* {_sym[_v]} {_k}" for _k, _v in inseguridad_simbolica().items())
          + "\n\n**Conclusión (3):** $B_{\\max}=(2^{w/2}-1)^2$; el programa es seguro con $B_{\\max}$ e inseguro con "
            "$B_{\\max}+1$, para todo $w$ par.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. (4) Terminación

    **Función de *ranking*** $V=n-s+1$ (como entero). Sólo hay un ciclo, `loop → body → loop`; las demás aristas
    no vuelven atrás, así que basta con que $V$ decrezca en ese ciclo y esté acotada inferiormente:

    * en `body` se cumple $s\le n$, luego $V\ge1$;
    * `body → loop` hace $s'=s+(t+2)$ **sin overflow**, luego $s'>s$ y $V'<V$ … **siempre que $t+2\ne0$**.

    **Un caso sutil.** $t+2$ se calcula módulo $2^w$: en un estado arbitrario con $t=2^w-2$ se tiene $t+2=0$,
    $s'=s$ y $V$ no baja. Hace falta un invariante auxiliar, y basta uno muy débil:

    $$\mathsf{Aux}\equiv(pc\ne\texttt{init}\to t\text{ impar})\wedge(pc=\texttt{body}\to s\le n)$$

    ($t$ impar ⇒ $t+2$ impar ⇒ $t+2\ne0$). Es inductivo por sí solo: $t=1$ al salir de `init` y $+2$ conserva la
    paridad módulo $2^w$ (por eso en el modelo simbólico $h$ tiene que ser par). Además no hay **bloqueos**: todo
    estado tiene sucesor (salvo `init` con el `assume` falso, que no es una ejecución). Terminar en un error también
    es terminar, así que la propiedad vale para **todo** $n$ (aquí sin `assume`).
    """)
    return


@app.function
def aux_terminacion(M, v):
    # [LLM]
    """pc ≠ init → t impar   ∧   pc = body → s ≤ n"""
    return And(Implies(v["pc"] != INIT, M.impar(v["t"])),
               Implies(v["pc"] == BODY, M.ule(v["s"], v["n"])))


@app.function
def ranking_directo(M, timeout_ms=60_000):
    # [LLM]
    """Aux inductivo; en body V ≥ 1; body → loop hace bajar V; sin bloqueos fuera de init."""
    res = {}
    r = M.check_inductive(lambda v: aux_terminacion(M, v), lambda v: aux_terminacion(M, v), timeout_ms)
    res["Aux es inductivo"] = all(x is True for x in r.values())
    a, b = M.declare("ra"), M.declare("rb")
    for nombre, f in [
        ("Aux ∧ body → V ≥ 1", And(M.dom(a), aux_terminacion(M, a), a["pc"] == BODY, Not(ranking(M, a) >= 1))),
        ("Aux ∧ body → loop ⇒ V' < V", And(aux_terminacion(M, a), a["pc"] == BODY, M.trans(a, b),
                                          b["pc"] == LOOP, Not(ranking(M, b) < ranking(M, a)))),
    ]:
        S = M.solver(timeout_ms)
        S.add(f)
        res[nombre] = M.veredicto(S.check())
    # sin bloqueos: todo estado (que no sea init con el assume falso) tiene sucesor
    u = M.declare("rs")
    S = M.solver(timeout_ms)
    S.add(M.dom(a), Or(a["pc"] != INIT, M.guarda_B(a)),
          ForAll([u[x] for x in M.vn + ["pc"]], Not(M.trans(a, u))))
    res["sin bloqueos"] = M.veredicto(S.check())
    # sin la paridad de t, V puede no bajar (t + 2 da la vuelta a 0)
    S = M.solver(timeout_ms)
    S.add(a["pc"] == BODY, M.trans(a, b), b["pc"] == LOOP, Not(ranking(M, b) < ranking(M, a)))
    r = S.check()
    res["contraejemplo sin Aux"] = M.value(S.model(), a) if r == sat else None
    return res


@app.cell
def _(W_MAIN):
    # [LLM]
    _sym = {True: "✅", False: "❌", None: "⏱"}
    _filas, _cex = [], None
    _k3 = "Aux ∧ body → loop ⇒ V' < V"
    for _nombre, _M in [(f"BitVec, w={W_MAIN}", RaizCFA(W_MAIN, None, "bv")), ("BitVec, w=32", RaizCFA(32, None, "bv")),
                        (f"Int, w={W_MAIN}", RaizCFA(W_MAIN, None, "int")), ("simbólico (todo w)", RaizCFA(None, None, "sym"))]:
        _t = time.time()
        _r = ranking_directo(_M)
        _cex = _cex or (_nombre, _r["contraejemplo sin Aux"])
        _filas.append(f"| {_nombre} | {'✅' if _r['Aux es inductivo'] else '❌'} | {_sym[_r['Aux ∧ body → V ≥ 1']]} | "
                      f"{_sym[_r[_k3]]} | {_sym[_r['sin bloqueos']]} | {time.time() - _t:.2f} |")
    mo.md("| modelo | Aux inductivo | V ≥ 1 en body | V' < V en body → loop | sin bloqueos | tiempo (s) |\n|---|---|---|---|---|---|\n"
          + "\n".join(_filas)
          + f"\n\nSin `Aux`, Z3 encuentra un estado en el que $V$ no baja ({_cex[0]}): "
            f"`(pc, n, r, s, t) = {_cex[1]}`, con $t+2\\equiv0 \\pmod{{2^w}}$.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.1 El *ranking* codificado en CHCs

    Al sistema **hacia delante** (sin consultas de error) se le añaden dos consultas:

    $$\mathsf{Body}(v)\wedge\neg(V(v)\ge1)\to\bot\qquad\qquad
    \mathsf{Body}(v)\wedge\neg\mathsf{ovf}\wedge\neg\big(V(n,r+1,s+t+2,t+2)<V(v)\big)\to\bot$$

    Si Spacer encuentra una solución, la de `Body` es justamente el invariante auxiliar que hace falta (no tiene por
    qué ser "t impar": puede ser, por ejemplo, una cota $t<c$ que impide que $t+2$ dé la vuelta). Se valida contra
    todas las cláusulas.
    """)
    return


@app.cell
def _(TIMEOUT_S):
    # [LLM]
    _filas, _ej = [], None
    for _w in (4, 6, 8):
        for _cod, (_modo, _f) in CODIFICACIONES.items():
            _M = RaizCFA(_w, None, _modo, _f)
            _r = resolver(_M, "post", "ninguna", TIMEOUT_S, con_ranking=True)
            _v = "—"
            if _r["res"] == "sat":
                _v = "✅" if all(x is True for x in validar(_M, "post", "ninguna", _r["sol"], True).values()) else "❌"
                if _modo == "int" and not _f and _ej is None:
                    _ej = (_w, simplify(_r["sol"]["Body"]))
            _filas.append(f"| {_w} | {_cod} | {_r['res']} | {_r['tiempo']:.2f} | {_v} |")
    mo.md("| w | codificación | Spacer | tiempo (s) | solución validada |\n|---|---|---|---|---|\n" + "\n".join(_filas)
          + (f"\n\nEjemplo (Int, w={_ej[0]}): `Body(v) ≡ {_ej[1]}`" if _ej else "")
          + "\n\nCon w = 12 Spacer ya no termina en 40 s en ninguna codificación: el *ranking* en CHCs tiene los "
            "mismos límites que la seguridad (sección 5.2). La prueba general es la directa de arriba.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.2 *Look-ahead*: cota exacta del número de pasos

    El ciclo da a lo sumo $\lfloor\sqrt n\rfloor\le h-1$ vueltas. Con BMC desde `init`, $n$ libre: en el paso $L$
    **todas** las ejecuciones han terminado (insatisfacible "no terminal") y en el paso $L-1$ todavía hay alguna
    (satisfacible): la cota es exacta. $L$ se calcula con el simulador y Z3 lo confirma.
    """)
    return


@app.function
def look_ahead(M, timeout_ms=None):
    # [LLM]
    """Cota exacta: en el paso L todas las ejecuciones han terminado y en L-1 no."""
    L = max(len(simular(n, M.w, M.B)) - 1 for n in range(2 ** M.w))
    S = M.solver(timeout_ms)
    st = [M.declare(k) for k in range(L + 1)]
    S.add(M.init(st[0]), M.guarda_B(st[0]))
    for k in range(L):
        S.add(M.trans(st[k], st[k + 1]))
    r1 = S.check(Not(M.terminal(st[L - 1])))
    wit = M.value(S.model(), st[0]) if r1 == sat else None
    r2 = S.check(Not(M.terminal(st[L])))
    return L, r1 == sat, wit, r2 == unsat


@app.cell
def _():
    # [LLM]
    _filas = []
    for _w in (4, 6, 8):
        _t = time.time()
        _L, _ok1, _wit, _ok2 = look_ahead(RaizCFA(_w, None, "bv"))
        _filas.append(f"| {_w} | {_L} | {2 ** (_w // 2) * 2 - 1} | {'✅' if _ok1 else '❌'} (n={_wit[1]}) | {'✅' if _ok2 else '❌'} | {time.time() - _t:.2f} |")
    mo.md("| w | L | 2h − 1 | en L−1 hay una sin terminar | en L todas han terminado | tiempo (s) |\n|---|---|---|---|---|---|\n"
          + "\n".join(_filas)
          + "\n\n$L=2h-1$. Por ejemplo, la ejecución que desborda ($n\\ge(h-1)^2$) da 1 paso de `init`, "
            "$h-2$ vueltas de 2 pasos, entra una vez más en `body` y va a `error_ovf`: $1+2(h-2)+2=2h-1$. "
            "Esta misma cota es la que hace completo el BMC de la sección 6.1.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Conclusiones

    | Apartado | Resultado | Método |
    |---|---|---|
    | (1) CFA | 5 nodos + `stop`, `error_ovf`, `error_assert`; wp por nodo; invariante $t=2r+1\wedge s=(r+1)^2\wedge r^2\le n$ | comprobado con el simulador; condiciones de verificación en `BitVec`, `Int` y simbólico |
    | (2) CHCs | sistemas hacia delante y hacia atrás, soluciones validadas | Spacer: caso seguro hasta $w=10$ como mucho (hacia atrás); `BitVec` el peor; el fantasma $q$ ayuda hacia delante; ninguno da el caso general |
    | (3) mayor $B$ | $B_{\max}=(2^{w/2}-1)^2$: seguro con $B_{\max}$, inseguro con $B_{\max}+1$ | invariante inductivo (para todo $w$, con $h$ simbólico), alcanzabilidad simbólica del error, BMC, búsqueda binaria y recorrido exhaustivo |
    | (4) terminación | termina siempre, en a lo sumo $2h-1$ pasos | *ranking* $V=n-s+1$ con el invariante auxiliar "$t$ impar" (directo, para todo $w$, y en CHCs para $w\le8$); *look-ahead* con cota exacta |

    * El invariante del ciclo es **no lineal** ($s=(r+1)^2$). Spacer, que trabaja con aritmética lineal, sólo
      puede verificar el programa para $w$ concretos usando cotas lineales específicas; la variable fantasma $q=r^2$
      hace lineal el `assert`, pero no el overflow.
    * El resultado general ($B_{\max}$ para todo $w$) se obtiene modelando $2^w$ como $h^2$ con $h$ simbólico y
      dejando que Z3 razone con aritmética no lineal sobre el invariante escrito a mano.
    * La terminación tiene un detalle que sólo aparece con aritmética modular: $t+2$ puede dar la vuelta a $0$, y
      hace falta saber que $t$ es impar.
    """)
    return


if __name__ == "__main__":
    app.run()
