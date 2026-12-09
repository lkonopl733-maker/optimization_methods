# -*- coding: utf-8 -*-
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt


def fmt_fr(val: Fraction) -> str:
    return f"{val.numerator}" if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def print_simplex_table(T, basis, col_names, title=""):
    if title:
        print(f"\n--- {title} ---")
    header = ["Базис"] + col_names + ["b"]
    widths = [max(8, len(h) + 2) for h in header]
    print(" | ".join(f"{h:>{w}}" for h, w in zip(header, widths)))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))

    m = len(T) - 1
    for i in range(m):
        b_name = col_names[basis[i]]
        row_vals = [b_name] + [fmt_fr(v) for v in T[i]]
        print(" | ".join(f"{s:>{w}}" for s, w in zip(row_vals, widths)))

    z_vals = ["Z/W"] + [fmt_fr(v) for v in T[-1]]
    print(" | ".join(f"{s:>{w}}" for s, w in zip(z_vals, widths)))


def current_x_from_table(T, basis, n_vars):
    x = [Fraction(0)] * n_vars
    for i, b_idx in enumerate(basis):
        if b_idx < n_vars:
            x[b_idx] = T[i][-1]
    return x


def simplex_max(c_fr, A_fr, b_fr, rule="dantzig", var_names=None, verbose=True):
    """
    Табличний симплекс-метод для max c^T x при A x <= b, x >= 0, b >= 0.
    Повертає: x_opt, z_opt, shadow_prices, history_records
    """
    m = len(A_fr)
    n = len(c_fr)
    if var_names is None:
        var_names = [f"x{j+1}" for j in range(n)] + [f"s{i+1}" for i in range(m)]

    # Таблиця: рядки A | I | b, останній рядок -c | 0 | 0
    T = []
    for i in range(m):
        slack = [Fraction(1 if i == j else 0) for j in range(m)]
        T.append([Fraction(v) for v in A_fr[i]] + slack + [Fraction(b_fr[i])])
    T.append([-Fraction(v) for v in c_fr] + [Fraction(0)] * (m + 1))

    basis = [n + i for i in range(m)]
    history = []
    k = 0

    while True:
        x_curr = current_x_from_table(T, basis, n)
        z_curr = T[-1][-1]
        if verbose:
            x_str = ", ".join(fmt_fr(v) for v in x_curr)
            print_simplex_table(
                T, basis, var_names,
                title=f"Таблиця {k} | базис={[var_names[b] for b in basis]} | x=({x_str}) | Z={fmt_fr(z_curr)}"
            )

        neg_cols = [j for j in range(n + m) if T[-1][j] < 0]
        if not neg_cols:
            history.append({
                "k": k,
                "x": x_curr,
                "Z": z_curr,
                "entering": None,
                "leaving": None,
                "pivot": None,
                "status": "OPTIMUM"
            })
            if verbose:
                x_str = ", ".join(fmt_fr(v) for v in x_curr)
                print(f"Крок {k}: від'ємних у рядку Z немає -> ОПТИМУМ у ({x_str}), Z* = {fmt_fr(z_curr)}")
            break

        if rule == "dantzig":
            col = min(neg_cols, key=lambda j: T[-1][j])
        elif rule == "bland":
            col = min(neg_cols)
        else:
            raise ValueError("Невідоме правило вибору стовпця: оберіть 'dantzig' або 'bland'.")

        ratios = [
            (T[i][-1] / T[i][col], i)
            for i in range(m)
            if T[i][col] > 0
        ]
        if not ratios:
            raise ValueError(f"Задача необмежена: у ведучому стовпці {var_names[col]} немає додатних елементів.")

        if rule == "bland":
            min_ratio = min(r[0] for r in ratios)
            # Bland: серед рядків з однаковим min ratio — виводимо змінну з найменшим індексом
            row = min(
                (i for rat, i in ratios if rat == min_ratio),
                key=lambda i: basis[i],
            )
        else:
            row = min(ratios, key=lambda item: (item[0], item[1]))[1]

        pivot_val = T[row][col]
        leaving_name = var_names[basis[row]]
        entering_name = var_names[col]

        history.append({
            "k": k,
            "x": x_curr,
            "Z": z_curr,
            "entering": entering_name,
            "leaving": leaving_name,
            "pivot": pivot_val,
            "status": "PIVOT"
        })

        if verbose:
            print(
                f"Перехід {k} -> {k+1}: вводимо {entering_name} (стовп. {var_names[col]}, Z_row={fmt_fr(T[-1][col])}), "
                f"виводимо {leaving_name} (рядок {row+1}), ведучий елемент = {fmt_fr(pivot_val)}"
            )

        # Перерахунок Гаусса-Жордана
        T[row] = [val / pivot_val for val in T[row]]
        pivot_row = T[row]
        for i in range(m + 1):
            if i != row and T[i][col] != 0:
                factor = T[i][col]
                T[i] = [orig - factor * p_elem for orig, p_elem in zip(T[i], pivot_row)]

        basis[row] = col
        k += 1

    x_opt = current_x_from_table(T, basis, n)
    z_opt = T[-1][-1]
    shadow_prices = T[-1][n:n + m]
    return x_opt, z_opt, shadow_prices, history, T, basis


def enumerate_vertices_part1(c_fr, A_fr, b_fr):
    """Перебір усіх перетинів прямих x1=0, x2=0 та a_i^T x = b_i для частини 1."""
    lines = [
        ("x1 = 0", Fraction(1), Fraction(0), Fraction(0)),
        ("x2 = 0", Fraction(0), Fraction(1), Fraction(0)),
    ]
    for idx, (row, rhs) in enumerate(zip(A_fr, b_fr), start=1):
        lines.append((f"обм.{idx}", row[0], row[1], rhs))

    feasible = []
    seen = set()
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            _, a1, b1, c1 = lines[i]
            _, a2, b2, c2 = lines[j]
            det = a1 * b2 - a2 * b1
            if det == 0:
                continue
            x1 = (c1 * b2 - c2 * b1) / det
            x2 = (a1 * c2 - a2 * c1) / det
            if x1 < 0 or x2 < 0:
                continue
            if all(row[0] * x1 + row[1] * x2 <= rhs for row, rhs in zip(A_fr, b_fr)):
                key = (x1, x2)
                if key not in seen:
                    seen.add(key)
                    z_val = c_fr[0] * x1 + c_fr[1] * x2
                    active = []
                    if x1 == 0:
                        active.append("x1=0")
                    if x2 == 0:
                        active.append("x2=0")
                    for idx, (row, rhs) in enumerate(zip(A_fr, b_fr), start=1):
                        if row[0] * x1 + row[1] * x2 == rhs:
                            active.append(f"обм.{idx}: {fmt_fr(row[0])}x1+{fmt_fr(row[1])}x2={fmt_fr(rhs)}")
                    feasible.append({"x1": x1, "x2": x2, "Z": z_val, "active": active})
    return feasible


def two_phase_min(w_fr, ge_rows, le_rows, verbose=True):
    """
    Двофазний симплекс-метод для min w^T x при:
      ge_rows: список (a_vec, rhs) для a_vec^T x >= rhs (rhs >= 0)
      le_rows: список (a_vec, rhs) для a_vec^T x <= rhs (rhs >= 0)
      x >= 0.
    """
    n = len(w_fr)
    m_ge = len(ge_rows)
    m_le = len(le_rows)
    m = m_ge + m_le

    n_surplus = m_ge
    n_slack = m_le
    n_art = m_ge

    var_names = (
        [f"x{j+1}" for j in range(n)]
        + [f"s_ge{i+1}" for i in range(n_surplus)]
        + [f"s_le{i+1}" for i in range(n_slack)]
        + [f"a{i+1}" for i in range(n_art)]
    )
    total_vars = len(var_names)

    T = []
    basis = []

    # >= : a^T x - s_ge + a_art = rhs
    for i, (a_vec, rhs) in enumerate(ge_rows):
        row = [Fraction(0)] * total_vars + [Fraction(rhs)]
        for j in range(n):
            row[j] = Fraction(a_vec[j])
        row[n + i] = Fraction(-1)
        art_col = n + n_surplus + n_slack + i
        row[art_col] = Fraction(1)
        T.append(row)
        basis.append(art_col)

    # <= : a^T x + s_le = rhs
    for i, (a_vec, rhs) in enumerate(le_rows):
        row = [Fraction(0)] * total_vars + [Fraction(rhs)]
        for j in range(n):
            row[j] = Fraction(a_vec[j])
        slack_col = n + n_surplus + i
        row[slack_col] = Fraction(1)
        T.append(row)
        basis.append(slack_col)

    # Фаза 1: максимізуємо (-A_sum). Будуємо рядок об'єктивної функції у тій же
    # конвенції, що й simplex_max: b-стовпець = поточне значення цільової,
    # входимо за від'ємними коефіцієнтами.
    z1 = [Fraction(0)] * (total_vars + 1)
    for i in range(m_ge):
        art_col = n + n_surplus + n_slack + i
        z1[art_col] = Fraction(-1)
    for i in range(m_ge):
        for j in range(total_vars + 1):
            z1[j] += T[i][j]
    # Після додавання рядків b = +sum rhs, коефіцієнти під x додатні.
    # Негація дає b = -sum rhs (= поточне -A_sum) і правильні знаки для входу.
    z1 = [-v for v in z1]

    T1 = [row[:] for row in T] + [z1]
    basis1 = list(basis)
    k = 0

    if verbose:
        print("\n================ ФАЗА 1 (мінімізація суми штучних змінних) ================")

    while True:
        x_curr = current_x_from_table(T1, basis1, n)
        neg_a = T1[-1][-1]
        if verbose:
            x_str = ", ".join(fmt_fr(v) for v in x_curr)
            print_simplex_table(
                T1, basis1, var_names,
                title=f"Фаза 1 · Таблиця {k} | базис={[var_names[b] for b in basis1]} | x=({x_str}) | -A_sum={fmt_fr(neg_a)}"
            )

        neg_cols = [j for j in range(total_vars) if T1[-1][j] < 0]
        if not neg_cols:
            break

        col = min(neg_cols, key=lambda j: T1[-1][j])
        ratios = [(T1[i][-1] / T1[i][col], i) for i in range(m) if T1[i][col] > 0]
        if not ratios:
            raise ValueError("Фаза 1: задача необмежена.")
        row = min(ratios, key=lambda item: (item[0], item[1]))[1]
        pivot_val = T1[row][col]

        if verbose:
            print(
                f"Фаза 1 · Перехід {k}->{k+1}: вводимо {var_names[col]}, виводимо {var_names[basis1[row]]}, "
                f"ведучий елемент = {fmt_fr(pivot_val)}"
            )

        T1[row] = [v / pivot_val for v in T1[row]]
        p_row = T1[row]
        for i in range(m + 1):
            if i != row and T1[i][col] != 0:
                fac = T1[i][col]
                T1[i] = [orig - fac * pe for orig, pe in zip(T1[i], p_row)]
        basis1[row] = col
        k += 1

    a_sum_final = -T1[-1][-1]
    if a_sum_final != 0:
        raise ValueError(
            f"Область допустимих розв'язків порожня: сума штучних змінних = {fmt_fr(a_sum_final)} != 0."
        )

    # Вилучаємо стовпці штучних змінних
    art_indices = set(range(n + n_surplus + n_slack, total_vars))
    keep_cols = [j for j in range(total_vars) if j not in art_indices]
    col_map = {old: new for new, old in enumerate(keep_cols)}
    new_var_names = [var_names[j] for j in keep_cols]

    T2_rows = []
    for i in range(m):
        new_row = [T1[i][j] for j in keep_cols] + [T1[i][-1]]
        T2_rows.append(new_row)

    basis2 = []
    for b_old in basis1:
        if b_old in col_map:
            basis2.append(col_map[b_old])
        else:
            raise ValueError("Штучна змінна залишилась у базисі після фази 1 (виродженість).")

    # Фаза 2: мінімізуємо W <=> максимізуємо (-W)
    n2 = len(new_var_names)
    z2 = [Fraction(0)] * (n2 + 1)
    for j in range(n):
        z2[j] = Fraction(w_fr[j])  # -d(-W)/dx_j = +w_j
    for i, b_col in enumerate(basis2):
        if z2[b_col] != 0:
            scale = z2[b_col]
            z2 = [z2[idx] - scale * T2_rows[i][idx] for idx in range(n2 + 1)]

    T2 = [r[:] for r in T2_rows] + [z2]
    k2 = 0

    if verbose:
        print("\n================ ФАЗА 2 (мінімізація W) ================")

    while True:
        x_curr = current_x_from_table(T2, basis2, n)
        neg_w = T2[-1][-1]
        if verbose:
            x_str = ", ".join(fmt_fr(v) for v in x_curr)
            print_simplex_table(
                T2, basis2, new_var_names,
                title=f"Фаза 2 · Таблиця {k2} | базис={[new_var_names[b] for b in basis2]} | x=({x_str}) | -W={fmt_fr(neg_w)}"
            )

        neg_cols = [j for j in range(n2) if T2[-1][j] < 0]
        if not neg_cols:
            break

        col = min(neg_cols, key=lambda j: T2[-1][j])
        ratios = [(T2[i][-1] / T2[i][col], i) for i in range(m) if T2[i][col] > 0]
        if not ratios:
            raise ValueError("Фаза 2: цільова функція необмежена.")
        row = min(ratios, key=lambda item: (item[0], item[1]))[1]
        pivot_val = T2[row][col]

        if verbose:
            print(
                f"Фаза 2 · Перехід {k2}->{k2+1}: вводимо {new_var_names[col]}, виводимо {new_var_names[basis2[row]]}, "
                f"ведучий елемент = {fmt_fr(pivot_val)}"
            )

        T2[row] = [v / pivot_val for v in T2[row]]
        p_row = T2[row]
        for i in range(m + 1):
            if i != row and T2[i][col] != 0:
                fac = T2[i][col]
                T2[i] = [orig - fac * pe for orig, pe in zip(T2[i], p_row)]
        basis2[row] = col
        k2 += 1

    x_opt = current_x_from_table(T2, basis2, n)
    w_opt = -T2[-1][-1]
    return x_opt, w_opt


def enumerate_vertices_part2(w_fr, ge_rows, le_rows):
    """Перебір вершин області допустимих розв'язків для частини 2."""
    lines = [
        ("x1 = 0", Fraction(1), Fraction(0), Fraction(0)),
        ("x2 = 0", Fraction(0), Fraction(1), Fraction(0)),
    ]
    for idx, (row, rhs) in enumerate(ge_rows, start=1):
        lines.append((f">={idx}", row[0], row[1], rhs))
    for idx, (row, rhs) in enumerate(le_rows, start=1):
        lines.append((f"<={idx}", row[0], row[1], rhs))

    feasible = []
    seen = set()
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            _, a1, b1, c1 = lines[i]
            _, a2, b2, c2 = lines[j]
            det = a1 * b2 - a2 * b1
            if det == 0:
                continue
            x1 = (c1 * b2 - c2 * b1) / det
            x2 = (a1 * c2 - a2 * c1) / det
            if x1 < 0 or x2 < 0:
                continue
            ok_ge = all(row[0] * x1 + row[1] * x2 >= rhs for row, rhs in ge_rows)
            ok_le = all(row[0] * x1 + row[1] * x2 <= rhs for row, rhs in le_rows)
            if ok_ge and ok_le:
                key = (x1, x2)
                if key not in seen:
                    seen.add(key)
                    w_val = w_fr[0] * x1 + w_fr[1] * x2
                    feasible.append({"x1": x1, "x2": x2, "W": w_val})
    return feasible


# ---МЕТОД РОЗЕНА З ЛР 12 НА ЧАСТИНІ 1 ЗІ СТАРТУ (0; 0)
def rosen_lp_part1(c_vec, A_mat, b_vec, x0=(0.0, 0.0), eps=1e-12, max_iter=30):
    """
    Метод проєкції градієнта (Розена) для максимізації Z = c^T x при A x <= b, x >= 0.
    Напрямок: d = P c. Множники з неправильним знаком (для нерівностей <=) відкидаються.
    """
    c = np.asarray(c_vec, dtype=float)
    A = np.asarray(A_mat, dtype=float)
    b = np.asarray(b_vec, dtype=float)
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    m = len(b)

    path = [x.copy()]
    z_path = [float(c @ x)]
    steps_log = []

    for k in range(max_iter):
        # Збираємо всі потенційно активні обмеження (ресурсні + границі x>=0)
        cand_rows = []
        cand_names = []
        cand_is_bound = []  # True for -x_j <= 0
        for i in range(m):
            if abs(A[i] @ x - b[i]) <= 1e-9:
                cand_rows.append(A[i].copy())
                cand_names.append(f"обм.{i+1}")
                cand_is_bound.append(False)
        for j in range(n):
            if abs(x[j]) <= 1e-9:
                e_neg = np.zeros(n)
                e_neg[j] = -1.0
                cand_rows.append(e_neg)
                cand_names.append(f"x{j+1}>=0")
                cand_is_bound.append(True)

        # Ітеративно відкидаємо обмеження з від'ємними множниками (умова Куна-Таккера)
        while True:
            if len(cand_rows) == 0:
                P = np.eye(n)
                u = np.array([])
                active_names = []
                break
            A_act = np.vstack(cand_rows)
            try:
                u = np.linalg.solve(A_act @ A_act.T, A_act @ c)
            except np.linalg.LinAlgError:
                # Лінійна залежність — використовуємо псевдообернену
                u = np.linalg.lstsq(A_act @ A_act.T, A_act @ c, rcond=None)[0]
            # Для обмежень g <= 0 множники мають бути >= 0 при оптимумі максимізації.
            # Відкидаємо ті, де u < -eps
            drop = [idx for idx, ui in enumerate(u) if ui < -1e-9]
            if not drop:
                P = np.eye(n) - A_act.T @ np.linalg.lstsq(A_act @ A_act.T, A_act, rcond=None)[0]
                active_names = list(cand_names)
                break
            # Видаляємо з найбільшим |від'ємним| множником (або всі)
            for idx in sorted(drop, reverse=True):
                cand_rows.pop(idx)
                cand_names.pop(idx)
                cand_is_bound.pop(idx)

        d = P @ c
        norm_d = np.linalg.norm(d)

        if norm_d <= eps:
            steps_log.append({
                "k": k,
                "x": x.copy(),
                "Z": float(c @ x),
                "active": active_names,
                "d": d.copy(),
                "h_max": 0.0,
                "u": u.copy() if len(u) else np.array([]),
                "status": "OPTIMUM"
            })
            break

        # Максимальний крок до найближчої неактивної стіни
        h_max = np.inf
        for i in range(m):
            ad = A[i] @ d
            if ad > 1e-12:
                slack = b[i] - A[i] @ x
                if slack >= -1e-12:
                    h_cand = max(0.0, slack / ad)
                    if h_cand < h_max:
                        h_max = h_cand
        for j in range(n):
            if d[j] < -1e-12 and x[j] >= -1e-12:
                h_cand = max(0.0, -x[j] / d[j])
                if h_cand < h_max:
                    h_max = h_cand

        if not np.isfinite(h_max) or h_max <= 0:
            # Якщо h_max=0 через чисельність — невеликий крок або стоп
            if norm_d > eps:
                # спробуємо дуже малий крок
                h_max = 1e-8
            else:
                steps_log.append({
                    "k": k, "x": x.copy(), "Z": float(c @ x),
                    "active": active_names, "d": d.copy(), "h_max": 0.0,
                    "u": u.copy() if len(u) else np.array([]), "status": "OPTIMUM"
                })
                break

        x_next = x + h_max * d
        # Чисельна проєкція на x>=0 і A x <= b
        x_next = np.maximum(x_next, 0.0)
        for i in range(m):
            viol = A[i] @ x_next - b[i]
            if viol > 1e-10:
                # легка корекція не потрібна при точному h_max
                pass

        steps_log.append({
            "k": k,
            "x": x.copy(),
            "Z": float(c @ x),
            "active": active_names,
            "d": d.copy(),
            "h_max": float(h_max),
            "u": u.copy() if len(u) else np.array([]),
            "status": "MOVE"
        })
        x = x_next
        path.append(x.copy())
        z_path.append(float(c @ x))

    return path, z_path, steps_log


if __name__ == "__main__":
    # ЧАСТИНА 1: ВАРІАНТ 19 (Z = 9x1 + 3x2 -> max)
    c1 = [Fraction(9), Fraction(3)]
    A1 = [
        [Fraction(1), Fraction(0)],   # x1 <= 5
        [Fraction(0), Fraction(1)],   # x2 <= 7
        [Fraction(1), Fraction(2)],   # x1 + 2x2 <= 17
    ]
    b1 = [Fraction(5), Fraction(7), Fraction(17)]

    print("=" * 84)
    print("ЧАСТИНА 1 · ВАРІАНТ 19: Z = 9x1 + 3x2 -> max")
    print("=" * 84)

    vertices_1 = enumerate_vertices_part1(c1, A1, b1)
    print("\nУсі вершини допустимої області Omega_1:")
    for v in vertices_1:
        act_str = ", ".join(v["active"])
        print(f"  ({fmt_fr(v['x1'])}; {fmt_fr(v['x2'])}) | Z = {fmt_fr(v['Z']):>3} | активні межі: {act_str}")

    print("\n--- Симплекс-метод: правило Данцига ---")
    x_d, z_d, y_d, hist_d, T_d, basis_d = simplex_max(c1, A1, b1, rule="dantzig", verbose=True)

    print("\n--- Симплекс-метод: правило Бленда ---")
    x_b, z_b, y_b, hist_b, T_b, basis_b = simplex_max(c1, A1, b1, rule="bland", verbose=True)

    print("\nПротокол переходів (Данциг):")
    for rec in hist_d:
        xs = f"({fmt_fr(rec['x'][0])}; {fmt_fr(rec['x'][1])})"
        if rec["status"] == "PIVOT":
            print(
                f"  k={rec['k']}: вершина {xs}, Z={fmt_fr(rec['Z'])}, "
                f"вводимо {rec['entering']}, виводимо {rec['leaving']}, елемент={fmt_fr(rec['pivot'])}"
            )
        else:
            print(f"  k={rec['k']}: вершина {xs}, Z={fmt_fr(rec['Z'])}, ОПТИМУМ")

    print("\nПротокол переходів (Бленд):")
    for rec in hist_b:
        xs = f"({fmt_fr(rec['x'][0])}; {fmt_fr(rec['x'][1])})"
        if rec["status"] == "PIVOT":
            print(
                f"  k={rec['k']}: вершина {xs}, Z={fmt_fr(rec['Z'])}, "
                f"вводимо {rec['entering']}, виводимо {rec['leaving']}, елемент={fmt_fr(rec['pivot'])}"
            )
        else:
            print(f"  k={rec['k']}: вершина {xs}, Z={fmt_fr(rec['Z'])}, ОПТИМУМ")

    # ---- Канонічна форма частини 1 ----
    print("\nКанонічна форма (частина 1):")
    print("  x1 + s1 = 5")
    print("  x2 + s2 = 7")
    print("  x1 + 2*x2 + s3 = 17")
    print("  x1, x2, s1, s2, s3 >= 0")
    print("  Z = 9*x1 + 3*x2 -> max")

    # ---- Тіньові ціни ----
    print("\nТіньові ціни з кінцевого рядка Z:")
    for idx, y_val in enumerate(y_d, start=1):
        print(f"  y_{idx} = {fmt_fr(y_val)} ({float(y_val):.4f})")

    # ---- Умова Куна–Таккера (повна) ----
    # grad Z = sum y_i * a_i  (станційність)
    # y_i >= 0                  (невід'ємність множників)
    # y_i * (b_i - a_i^T x*) = 0  (доповнювальна нежорсткість)
    grad_z = np.array([float(c1[0]), float(c1[1])])
    a_act_1 = np.array([float(A1[0][0]), float(A1[0][1])])
    a_act_2 = np.array([float(A1[1][0]), float(A1[1][1])])
    a_act_3 = np.array([float(A1[2][0]), float(A1[2][1])])
    lhs_kkt = float(y_d[0]) * a_act_1 + float(y_d[1]) * a_act_2 + float(y_d[2]) * a_act_3
    print("\nПеревірка умови Куна–Таккера:")
    print(f"  1) станційність:  grad(Z) = {grad_z}")
    print(f"     sum(y_i * a_i) = {lhs_kkt}")
    print(f"     рівність виконується: {np.allclose(grad_z, lhs_kkt)}")

    print("  2) невід'ємність множників:")
    for idx, y_val in enumerate(y_d, start=1):
        ok = y_val >= 0
        print(f"     y_{idx} = {fmt_fr(y_val)} >= 0  -> {'OK' if ok else 'ПОРУШЕНО'}")

    print("  3) доповнювальна нежорсткість  y_i * s_i* = 0:")
    # запаси (slack) в оптимумі: s_i* = b_i - a_i^T x*
    x_star = [float(x_d[0]), float(x_d[1])]
    for i in range(len(b1)):
        slack_i = float(b1[i]) - (float(A1[i][0]) * x_star[0] + float(A1[i][1]) * x_star[1])
        prod = float(y_d[i]) * slack_i
        print(f"     y_{i+1} * s_{i+1}* = {fmt_fr(y_d[i])} * {slack_i:g} = {prod:g}  -> {'OK' if abs(prod) < 1e-9 else 'ПОРУШЕНО'}")

    # ---- Двоїста задача (повний запис) ----
    w_dual_opt = sum(b1[i] * y_d[i] for i in range(len(b1)))
    print("\nДвоїста задача:")
    print("  W_d = 5*y1 + 7*y2 + 17*y3  ->  min")
    print("  обмеження:")
    print("    y1 + y3      >= 9")
    print("    y2 + 2*y3    >= 3")
    print("    y1, y2, y3   >= 0")
    print(
        f"  Оптимум: y* = ({fmt_fr(y_d[0])}; {fmt_fr(y_d[1])}; {fmt_fr(y_d[2])}), "
        f"W_d* = {fmt_fr(w_dual_opt)} = Z*"
    )

    # ЧАСТИНА 2: ВАРІАНТ 19 (W = 7x1 + 4x2 -> min, 3x1 + 2x2 >= 31, x1 <= 7, x2 <= 8)
    print("\n" + "=" * 84)
    print("ЧАСТИНА 2 · ВАРІАНТ 19: W = 7x1 + 4x2 -> min (двофазний метод)")
    print("=" * 84)

    print("\nКанонічна форма (частина 2):")
    print("  3*x1 + 2*x2 - s_ge1 + a1 = 31")
    print("  x1 + s_le1 = 7")
    print("  x2 + s_le2 = 8")
    print("  x1, x2, s_ge1, s_le1, s_le2, a1 >= 0")
    print("  Фаза 1: min A_sum = a1")
    print("  Фаза 2: min W = 7*x1 + 4*x2")

    w2 = [Fraction(7), Fraction(4)]
    ge_2 = [([Fraction(3), Fraction(2)], Fraction(31))]
    le_2 = [
        ([Fraction(1), Fraction(0)], Fraction(7)),
        ([Fraction(0), Fraction(1)], Fraction(8)),
    ]

    x_p2, w_p2 = two_phase_min(w2, ge_2, le_2, verbose=True)
    print(f"\nРезультат двофазного методу: x* = ({fmt_fr(x_p2[0])}; {fmt_fr(x_p2[1])}), W* = {fmt_fr(w_p2)}")

    verts_2 = enumerate_vertices_part2(w2, ge_2, le_2)
    print("Перевірка перебором вершин області частини 2:")
    for v in verts_2:
        print(f"  ({fmt_fr(v['x1'])}; {fmt_fr(v['x2'])}) -> W = {fmt_fr(v['W'])}")

   
    #МЕТОД РОЗЕНА ЗІ СТАРТУ (0; 0) НА ЧАСТИНІ 1
    print("\n" + "=" * 84)
    print("БОНУС (+БАЛИ) · МЕТОД РОЗЕНА НА ЧАСТИНІ 1 ЗІ СТАРТУ (0; 0)")
    print("=" * 84)
    path_r, z_r, log_r = rosen_lp_part1(
        [float(v) for v in c1],
        [[float(x) for x in row] for row in A1],
        [float(v) for v in b1],
        x0=(0.0, 0.0)
    )
    for item in log_r:
        u_str = ", ".join(f"{val:.4f}" for val in item["u"]) if len(item["u"]) > 0 else "—"
        print(
            f"  Крок {item['k']}: x=({item['x'][0]:.2f}; {item['x'][1]:.2f}), Z={item['Z']:.2f}, "
            f"активні={item['active']}, d=({item['d'][0]:.2f}; {item['d'][1]:.2f}), "
            f"h_max={item['h_max']:.2f}, u=[{u_str}], статус={item['status']}"
        )
    print(
        f"Підсумок Розена: фінальна точка ({path_r[-1][0]:.2f}; {path_r[-1][1]:.2f}), "
        f"Z* = {z_r[-1]:.2f}; "
        f"множники при активних обмеженнях збігаються з тіньовими цінами симплекс-методу."
    )

    # ГРАФІКИ: ОБЛАСТЬ OMEGA_1, ЛІНІЇ РІВНЯ, ШЛЯХИ ДАНЦИГА, БЛЕНДА ТА РОЗЕНА
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    # Лівий графік: область Omega_1, лінії рівня Z, шляхи Данцига та Бленда
    ax1 = axes[0]
    x1_grid = np.linspace(-1, 8.5, 400)
    x2_grid = np.linspace(-1, 9.5, 400)
    X1, X2 = np.meshgrid(x1_grid, x2_grid)
    Z_grid = 9.0 * X1 + 3.0 * X2

    cs = ax1.contour(X1, X2, Z_grid, levels=[0, 15, 30, 45, 63, 75], colors="steelblue", linestyles="--", linewidths=0.9)
    ax1.clabel(cs, inline=True, fontsize=8, fmt="Z=%.0f")

    feas1 = (X1 >= 0) & (X2 >= 0) & (X1 <= 5) & (X2 <= 7) & (X1 + 2 * X2 <= 17)
    ax1.contourf(X1, X2, feas1.astype(int), levels=[0.5, 1.5], colors=["#c9f2c7"], alpha=0.55)

    # Межі обмежень
    ax1.axvline(5, color="green", lw=1.6, ls="-.", label="x1 = 5")
    ax1.axhline(7, color="darkorange", lw=1.6, ls="-.", label="x2 = 7")
    xx = np.linspace(0, 8, 200)
    ax1.plot(xx, (17.0 - xx) / 2.0, color="purple", lw=1.6, ls="-.", label="x1 + 2x2 = 17")

    # Вершини
    for v in vertices_1:
        vx, vy, vz = float(v["x1"]), float(v["x2"]), float(v["Z"])
        ax1.scatter([vx], [vy], color="black", s=45, zorder=5)
        ax1.annotate(f"({vx:g};{vy:g}), Z={vz:g}", (vx, vy), textcoords="offset points", xytext=(6, 6), fontsize=8)

    # Оптимум (5; 6)
    ax1.scatter([5], [6], color="crimson", s=110, zorder=6, edgecolors="k", label="Оптимум (5; 6), Z*=63")

    # Шлях Данцига
    d_pts = np.array([[float(r["x"][0]), float(r["x"][1])] for r in hist_d])
    ax1.plot(d_pts[:, 0], d_pts[:, 1], "o-", color="crimson", lw=2.3, ms=6, zorder=5, label="Шлях Данцига: (0;0)->(5;0)->(5;6)")

    # Шлях Бленда
    b_pts = np.array([[float(r["x"][0]), float(r["x"][1])] for r in hist_b])
    ax1.plot(b_pts[:, 0], b_pts[:, 1], "s--", color="navy", lw=1.6, ms=5, zorder=4, label="Шлях Бленда (збігається на цій задачі)")

    ax1.set_xlim(-0.8, 8.2)
    ax1.set_ylim(-0.8, 9.2)
    ax1.set_xlabel("x1")
    ax1.set_ylabel("x2")
    ax1.set_title("Частина 1 · Область Ω₁, лінії рівня та шляхи симплексу")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=7.5)

    # Правий графік: порівняння шляху методу Розена (зі старту (0; 0)) з оптимумом
    ax2 = axes[1]
    ax2.contour(X1, X2, Z_grid, levels=[0, 15, 30, 45, 63, 75], colors="steelblue", linestyles="--", linewidths=0.9)
    ax2.contourf(X1, X2, feas1.astype(int), levels=[0.5, 1.5], colors=["#c9f2c7"], alpha=0.55)
    ax2.axvline(5, color="green", lw=1.6, ls="-.")
    ax2.axhline(7, color="darkorange", lw=1.6, ls="-.")
    ax2.plot(xx, (17.0 - xx) / 2.0, color="purple", lw=1.6, ls="-.")

    r_pts = np.array(path_r)
    ax2.plot(r_pts[:, 0], r_pts[:, 1], "D-", color="darkviolet", lw=2.2, ms=6, zorder=6, label="Метод Розена (старт (0; 0))")
    for idx_p, pt in enumerate(r_pts):
        ax2.annotate(
            f"k={idx_p}: ({pt[0]:g};{pt[1]:g}), Z={9*pt[0]+3*pt[1]:g}",
            (pt[0], pt[1]), textcoords="offset points", xytext=(6, -12 if idx_p == 1 else 7), fontsize=8
        )

    ax2.set_xlim(-0.8, 8.2)
    ax2.set_ylim(-0.8, 9.2)
    ax2.set_xlabel("x1")
    ax2.set_ylabel("x2")
    ax2.set_title("Бонус · Метод Розена з (0; 0) на задачі частини 1")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig('lab13_variant19.png', dpi=150, bbox_inches='tight')
    print('\nГрафік збережено: lab13_variant19.png')
    plt.show()