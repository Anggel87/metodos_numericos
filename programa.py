import streamlit as st
import sympy as sp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

st.set_page_config(page_title="Métodos Numéricos", layout="centered")

MAX_ABS = 1e12
x_sym, y_sym = sp.symbols("x y")

SAFE_LOCALS = {
    "x": x_sym,
    "y": y_sym,
    "pi": sp.pi,
    "E": sp.E,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
}

st.title("Métodos Numéricos")
st.caption("Rivera Saucedo Angel Heriberto - 8°A")


def _to_float(v):
    try:
        fv = float(v)
    except Exception:
        return None
    if fv != fv:
        return None
    if fv == float("inf") or fv == float("-inf"):
        return None
    return fv


def _stable6(a, b):
    if a is None or b is None:
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return round(a, 6) == round(b, 6)


def parse_fxy(expr_text: str):
    expr = sp.sympify(expr_text, locals=SAFE_LOCALS)
    f = sp.lambdify((x_sym, y_sym), expr, "numpy")
    return expr, f


def parse_fx(expr_text: str):
    x = sp.symbols("x")
    expr = sp.sympify(expr_text, locals={**SAFE_LOCALS, "x": x})
    return x, expr

def euler_mejorado_heun_to_xf(f, x0, y0, h, xf):
    rows = []
    x = float(x0)
    y = float(y0)

    rows.append({
        "i": 0, "x": x, "y": y,
        "k1": np.nan, "y_pred": np.nan, "k2": np.nan,
        "y_next": np.nan,
        "error": np.nan,
        "stop": ""
    })

    i = 0
    while x < xf - 1e-15:
        i += 1
        h_used = min(float(h), float(xf) - float(x))

        k1 = _to_float(f(x, y))
        if k1 is None:
            rows.append({
                "i": i, "x": x + h_used, "y": np.nan,
                "k1": np.nan, "y_pred": np.nan, "k2": np.nan, "y_next": np.nan,
                "error": np.nan,
                "stop": "Error: k1 no finito"
            })
            break

        y_pred = y + h_used * k1
        x_next = x + h_used

        k2 = _to_float(f(x_next, y_pred))
        if k2 is None:
            rows.append({
                "i": i, "x": x_next, "y": np.nan,
                "k1": k1, "y_pred": y_pred, "k2": np.nan, "y_next": np.nan,
                "error": np.nan,
                "stop": "Error: k2 no finito"
            })
            break

        y_next = y + (h_used / 2.0) * (k1 + k2)
        err = abs(y_next - y) if (y_next is not None and math.isfinite(y_next) and math.isfinite(y)) else np.nan

        stop_msg = ""
        if y_next is None or (not math.isfinite(y_next)):
            stop_msg = "Se detuvo: y no finito."
        elif abs(y_next) > MAX_ABS:
            stop_msg = "Se detuvo: y creció demasiado."
        elif _stable6(y_next, y):
            stop_msg = "Se detuvo: y se estabilizó (6 decimales)."

        rows.append({
            "i": i,
            "x": x_next,
            "y": y_next,
            "k1": k1,
            "y_pred": y_pred,
            "k2": k2,
            "y_next": y_next,
            "error": err,
            "stop": stop_msg
        })

        x, y = x_next, y_next
        if stop_msg:
            break

        if i >= 5000:
            rows[-1]["stop"] = "Se detuvo: límite interno (5000)."
            break

    return pd.DataFrame(rows)

def runge_kutta_4_to_xf(f, x0, y0, h, xf):
    rows = []
    x = float(x0)
    y = float(y0)

    rows.append({
        "i": 0, "x": x, "y": y,
        "k1": np.nan, "k2": np.nan, "k3": np.nan, "k4": np.nan,
        "y_next": np.nan,
        "error": np.nan,
        "stop": ""
    })

    i = 0
    while x < xf - 1e-15:
        i += 1
        h_used = min(float(h), float(xf) - float(x))

        k1 = _to_float(f(x, y))
        k2 = _to_float(f(x + h_used / 2.0, y + (h_used / 2.0) * (k1 if k1 is not None else 0.0)))
        k3 = _to_float(f(x + h_used / 2.0, y + (h_used / 2.0) * (k2 if k2 is not None else 0.0)))
        k4 = _to_float(f(x + h_used, y + h_used * (k3 if k3 is not None else 0.0)))

        if any(v is None for v in [k1, k2, k3, k4]):
            rows.append({
                "i": i, "x": x + h_used, "y": np.nan,
                "k1": k1 if k1 is not None else np.nan,
                "k2": k2 if k2 is not None else np.nan,
                "k3": k3 if k3 is not None else np.nan,
                "k4": k4 if k4 is not None else np.nan,
                "y_next": np.nan,
                "error": np.nan,
                "stop": "Error: k no finito"
            })
            break

        y_next = y + (h_used / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x_next = x + h_used
        err = abs(y_next - y) if (y_next is not None and math.isfinite(y_next) and math.isfinite(y)) else np.nan

        stop_msg = ""
        if y_next is None or (not math.isfinite(y_next)):
            stop_msg = "Se detuvo: y no finito."
        elif abs(y_next) > MAX_ABS:
            stop_msg = "Se detuvo: y creció demasiado."
        elif _stable6(y_next, y):
            stop_msg = "Se detuvo: y se estabilizó (6 decimales)."

        rows.append({
            "i": i,
            "x": x_next,
            "y": y_next,
            "k1": k1, "k2": k2, "k3": k3, "k4": k4,
            "y_next": y_next,
            "error": err,
            "stop": stop_msg
        })

        x, y = x_next, y_next
        if stop_msg:
            break

        if i >= 5000:
            rows[-1]["stop"] = "Se detuvo: límite interno (5000)."
            break

    return pd.DataFrame(rows)

def newton_raphson_by_decimals(f_expr, x0, decimals):
    x = sp.symbols("x")
    f = sp.lambdify(x, f_expr, "numpy")
    fprime_expr = sp.diff(f_expr, x)
    fprime = sp.lambdify(x, fprime_expr, "numpy")

    rows = []
    xn = float(x0)

    tol = 0.5 * (10 ** (-int(decimals)))
    max_iter = 80
    prev_round = None

    for i in range(1, max_iter + 1):
        fxn = _to_float(f(xn))
        fpxn = _to_float(fprime(xn))

        if fxn is None or fpxn is None:
            rows.append({"i": i, "x_n": xn, "f(x_n)": np.nan, "f'(x_n)": np.nan, "x_{n+1}": np.nan, "error": np.nan, "stop": "Se detuvo: f(x) o f'(x) no finito."})
            break

        if fpxn == 0:
            rows.append({"i": i, "x_n": xn, "f(x_n)": fxn, "f'(x_n)": fpxn, "x_{n+1}": np.nan, "error": np.nan, "stop": "Se detuvo: derivada = 0."})
            break

        x_next = xn - fxn / fpxn
        err = abs(x_next - xn)

        stop_msg = ""
        if not math.isfinite(x_next) or abs(x_next) > MAX_ABS:
            stop_msg = "Se detuvo: x creció demasiado o no es finito."
        else:
            r_now = round(float(x_next), int(decimals))
            if prev_round is not None and r_now == prev_round:
                stop_msg = "Se detuvo: x se estabilizó (decimales)."
            prev_round = r_now

            if err < tol:
                stop_msg = stop_msg or "Se detuvo: alcanzó la precisión solicitada."

        rows.append({"i": i, "x_n": xn, "f(x_n)": fxn, "f'(x_n)": fpxn, "x_{n+1}": x_next, "error": err, "stop": stop_msg})

        xn = float(x_next)
        if stop_msg:
            break

    return pd.DataFrame(rows), fprime_expr


metodo = st.selectbox("Método", ["Euler Mejorado (Heun)", "Runge-Kutta 4 (RK4)", "Newton-Raphson"])

st.write("")

if metodo in ["Euler Mejorado (Heun)", "Runge-Kutta 4 (RK4)"]:
    f_text = st.text_input("f(x, y)", value="x + y")
    x0 = st.number_input("x0", value=0.0, format="%.6f")
    y0 = st.number_input("y0", value=1.0, format="%.6f")
    h = st.number_input("h", value=0.2, format="%.6f")
    xf = st.number_input("x_final", value=2.0, format="%.6f")

    calcular = st.button("Calcular")

    if calcular:
        if h <= 0:
            st.error("h debe ser > 0.")
            st.stop()
        if xf <= x0:
            st.error("x_final debe ser > x0.")
            st.stop()

        try:
            f_expr, f = parse_fxy(f_text)
        except Exception as e:
            st.error(f"No pude interpretar f(x,y). Detalle: {e}")
            st.stop()

        if metodo == "Euler Mejorado (Heun)":
            df = euler_mejorado_heun_to_xf(f, x0, y0, h, xf)
        else:
            df = runge_kutta_4_to_xf(f, x0, y0, h, xf)

        st.write("Ecuación:")
        st.latex(rf"y' = {sp.latex(f_expr)}")

        st.write("Tabla:")
        st.dataframe(df.round(6), use_container_width=True)

        st.write("Gráfica:")
        xs = df["x"].to_numpy(dtype=float)
        ys = df["y"].to_numpy(dtype=float)

        fig, ax = plt.subplots()
        ax.plot(xs, ys, marker="o")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True)
        st.pyplot(fig)

        last_stop = ""
        if len(df) > 0 and "stop" in df.columns:
            last_stop = str(df.iloc[-1]["stop"] or "").strip()
        if last_stop:
            st.warning(last_stop)

else:
    f_text = st.text_input("f(x)", value="x**3 - x - 2")
    x0 = st.number_input("x0", value=1.0, format="%.6f")
    cifras = st.number_input("Cifras decimales", value=6, min_value=1, max_value=15, step=1)

    calcular = st.button("Calcular")

    if calcular:
        try:
            _, f_expr = parse_fx(f_text)
        except Exception as e:
            st.error(f"No pude interpretar f(x). Detalle: {e}")
            st.stop()

        df, fprime_expr = newton_raphson_by_decimals(f_expr, x0, int(cifras))

        st.write("Función:")
        st.latex(rf"f(x) = {sp.latex(f_expr)}")
        st.write("Derivada:")
        st.latex(rf"f'(x) = {sp.latex(fprime_expr)}")

        st.write("Tabla:")
        st.dataframe(df.round(int(cifras)), use_container_width=True)

        st.write("Gráfica:")
        f_np = sp.lambdify(sp.symbols("x"), f_expr, "numpy")

        xs_it = df["x_n"].to_numpy(dtype=float) if len(df) else np.array([x0])
        xmin = float(np.nanmin(xs_it)) - 5
        xmax = float(np.nanmax(xs_it)) + 5
        x_vals = np.linspace(xmin, xmax, 400)
        y_vals = f_np(x_vals)

        fig, ax = plt.subplots()
        ax.plot(x_vals, y_vals)
        ax.axhline(0)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.grid(True)
        st.pyplot(fig)

        last_stop = ""
        if len(df) > 0 and "stop" in df.columns:
            last_stop = str(df.iloc[-1]["stop"] or "").strip()
        if last_stop:
            st.warning(last_stop)