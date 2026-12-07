# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt


# Функція, градієнт і обмеження (19 варіант)
def F(x):
    x1, x2 = float(x[0]), float(x[1])
    return 4.0 * x1**2 + 2.0 * x2**2 + 2.0 * x1 * x2 + 2.0 * x1 - 10.0 * x2


def gradF(x):
    x1, x2 = float(x[0]), float(x[1])
    return np.array([
        8.0 * x1 + 2.0 * x2 + 2.0,
        2.0 * x1 + 4.0 * x2 - 10.0
    ], dtype=float)


# Обмеження у формі aᵀx ≤ b (нормаль назовні Ω):
# Стіна 1: 2x1 - x2 ≥ 6  →  -2x1 + x2 ≤ -6
# Стіна 2: x2 ≤ -4       →   0·x1 + 1·x2 ≤ -4
# Стіна 3: x1 ≥ 1        →  -1·x1 + 0·x2 ≤ -1  (для прогону з відпусканням стіни)
A_full = np.array([
    [-2.0, 1.0],   # стіна 1 (індекс 0)
    [ 0.0, 1.0],   # стіна 2 (індекс 1)
    [-1.0, 0.0]    # стіна 3 (індекс 2)
], dtype=float)
b_full = np.array([-6.0, -4.0, -1.0], dtype=float)

# Контрольні аналітичні значення (варіант 19)
x_star_1   = np.array([2.4375, -1.125])
lam_star_1 = 9.625
F_star_1   = F(x_star_1)

x_star_2   = np.array([1.0, -4.0])
lam_star_2 = np.array([1.0, 23.0])
F_star_2   = F(x_star_2)


# ОДНОВИМІРНИЙ ПОШУК (Свенн + золотий переріз)
def svenn_bracket(phi, h0=0.0, delta=0.01, max_steps=100):
    f0 = phi(h0)
    f_plus = phi(h0 + delta)
    f_minus = phi(h0 - delta)

    if f_plus <= f0:
        step = delta
        prev_h, curr_h = h0, h0 + step
        prev_f, curr_f = f0, f_plus
        k = 1
        while curr_f <= prev_f and k < max_steps:
            step *= 2.0
            next_h = curr_h + step
            next_f = phi(next_h)
            prev_h, curr_h = curr_h, next_h
            prev_f, curr_f = curr_f, next_f
            k += 1
        a = min(h0, curr_h - step) if step > delta else min(prev_h, curr_h)
        b = max(h0, curr_h)
        return a, b
    elif f_minus <= f0:
        step = -delta
        prev_h, curr_h = h0, h0 + step
        prev_f, curr_f = f0, f_minus
        k = 1
        while curr_f <= prev_f and k < max_steps:
            step *= 2.0
            next_h = curr_h + step
            next_f = phi(next_h)
            prev_h, curr_h = curr_h, next_h
            prev_f, curr_f = curr_f, next_f
            k += 1
        return min(prev_h, curr_h), max(prev_h, curr_h)
    else:
        return h0 - delta, h0 + delta


def golden_section(phi, a, b, tol=1e-9, max_iter=300):
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = phi(c), phi(d)
    it = 0
    while abs(b - a) > tol and it < max_iter:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = phi(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = phi(d)
        it += 1
    return 0.5 * (a + b)


def line_search(phi, hmax=np.inf, delta0=0.01, tol=1e-9):
    def phi_safe(h):
        if h > hmax + 1e-13:
            return 1e30
        return phi(h)

    a, b = svenn_bracket(phi_safe, h0=0.0, delta=delta0)
    a = max(0.0, a)
    b = min(b, hmax)
    if b <= a + 1e-15:
        return 0.0
    h_star = golden_section(phi_safe, a, b, tol=tol)
    if abs(h_star - hmax) <= 1e-6:
        return hmax
    return min(h_star, hmax)


# МЕТОД РОЗЕНА (проєкція градієнта)
def rosen_method(F, gradF, A, b, x0, eps=0.01, max_iter=60, verbose=True):
    x = np.array(x0, dtype=float).copy()
    n = len(x)
    m = len(b)
    NF = 0
    Ngrad = 0
    protocol = []

    # Крок 0: проєкція недопустимого старту в допустиму область Ω (усі A@x - b <= 0)
    proj_steps = 0
    while proj_steps < 50:
        g = A @ x - b
        if not np.any(g > 1e-9):
            break
        j = int(np.argmax(g))
        a_j = A[j]
        x = x - (g[j] / (a_j @ a_j)) * a_j
        proj_steps += 1
        if verbose:
            print(f"Крок 0.{proj_steps} (проєкція на стіну {j + 1}): x = ({x[0]:.6f}; {x[1]:.6f})")

    I = [j for j in range(m) if abs(A[j] @ x - b[j]) < 1e-8]

    for k in range(max_iter):
        gr = gradF(x)
        Ngrad += 1

        if len(I) == 0:
            P = np.eye(n)
            AI = np.empty((0, n))
        else:
            AI = A[I]
            ATA = AI @ AI.T
            P = np.eye(n) - AI.T @ np.linalg.solve(ATA, AI)

        d = -P @ gr
        norm_d = np.linalg.norm(d)

        f_curr = F(x)
        NF += 1

        row = {
            "k": k, "x": x.copy(), "I": list(I), "d": d.copy(),
            "norm_d": norm_d, "hmax": None, "h": None,
            "F": f_curr, "NF": NF, "u": None
        }

        if norm_d <= eps:
            if len(I) == 0:
                u = np.array([])
            else:
                u = -np.linalg.solve(AI @ AI.T, AI @ gr)
            row["u"] = u.copy()
            protocol.append(row)

            if np.all(u >= -1e-8):
                if verbose:
                    f_star_val = F(x)
                    NF += 1
                    row["NF"] = NF
                    active_ua = [idx + 1 for idx in I]
                    print(f"\n>>> ЗУПИНКА на ітерації {k}: ||d|| = {norm_d:.2e} ≤ ε, усі u ≥ 0")
                    print(f"Активні стіни (з 1): {active_ua}")
                    print(f"x*         = ({x[0]:.8f}; {x[1]:.8f})")
                    print(f"F*         = {f_star_val:.8f}")
                    print(f"λ = u      = {u}")
                    print(f"A·x* − b   = {A @ x - b}")
                    print("Перевірка Кун–Таккера (∇F = −A_Iᵀ u):")
                    print(f"  ∇F(x*)   = {gr}")
                    if len(I) > 0:
                        neg_Atu = -AI.T @ u
                        print(f"  −A_Iᵀ u    = {neg_Atu}")
                        print(f"  ||∇F + A_Iᵀ u|| = {np.linalg.norm(gr + AI.T @ u):.2e}")
                    print(f"Разом: NF = {NF}, N∇F = {Ngrad}")
                return x, u, protocol, NF, Ngrad
            else:
                idx_min = int(np.argmin(u))
                j_rel = I[idx_min]
                if verbose:
                    print(f"Іт. {k}: ||d|| = {norm_d:.2e} ≤ ε, але u[{j_rel + 1}] = {u[idx_min]:.6f} < 0 → відпускаємо стіну {j_rel + 1}")
                I.remove(j_rel)
                continue

        # Паркан hmax за неактивними стінами попереду
        hmax = np.inf
        j_hit = None
        for j in range(m):
            if j not in I:
                ajd = A[j] @ d
                if ajd > 1e-12:
                    hj = (b[j] - A[j] @ x) / ajd
                    if -1e-12 <= hj < hmax:
                        hmax = max(0.0, hj)
                        j_hit = j
        row["hmax"] = hmax

        def phi(h):
            nonlocal NF
            NF += 1
            return F(x + h * d)

        h = line_search(phi, hmax=hmax, tol=1e-9)

        hit_wall = (j_hit is not None) and np.isfinite(hmax) and (abs(h - hmax) <= 1e-6)
        if hit_wall:
            h = hmax
            x_new = x + hmax * d
            if j_hit not in I:
                I.append(j_hit)
            if verbose:
                print(f"Іт. {k}: уперлись у паркан — стіна {j_hit + 1} стає активною при h = {h:.6f}")
        else:
            x_new = x + h * d

        row["h"] = h

        f_next = F(x_new)
        NF += 1
        row["NF"] = NF
        protocol.append(row)

        if verbose:
            hmax_str = f"{hmax:.5f}" if np.isfinite(hmax) else "∞"
            i_str = [idx + 1 for idx in I]
            print(f"Іт. {k:2d}: x_next=({x_new[0]:8.5f}; {x_new[1]:8.5f})  I={i_str}  "
                  f"d=({d[0]:7.3f}; {d[1]:7.3f})  hmax={hmax_str}  "
                  f"h={h:.6f}  F={f_next:.4f}  NF={NF}")

        x = x_new

    print("Досягнуто max_iter")
    return x, None, protocol, NF, Ngrad


# МЕТОД ПРОЄКЦІЇ ТОЧКИ НА КОЛО (бонусне завдання)
def project_outside_circle(y, R=4.0):
    norm = np.linalg.norm(y)
    if norm >= R - 1e-12:
        return y.copy()
    if norm < 1e-15:
        return np.array([R, 0.0], dtype=float)
    return y * (R / norm)


def projected_gradient_circle(F, gradF, x0, h=0.1, R=4.0, eps=0.01, max_iter=200, verbose=True):
    x = np.array(x0, dtype=float).copy()
    protocol = []
    Ngrad = 0

    for k in range(max_iter):
        gr = gradF(x)
        Ngrad += 1
        y = x - h * gr
        x_new = project_outside_circle(y, R=R)
        step = np.linalg.norm(x_new - x)

        protocol.append({
            "k": k, "x": x.copy(), "x_new": x_new.copy(),
            "step": step, "F": F(x), "norm": np.linalg.norm(x)
        })

        if verbose and (k < 6 or k % 20 == 0 or step <= eps):
            print(f"Іт. {k:3d}: x=({x[0]:8.4f}; {x[1]:8.4f})  "
                  f"||x||={np.linalg.norm(x):.4f}  F={F(x):9.4f}  крок={step:.5f}")

        if step <= eps:
            if verbose:
                print(f"\n>>> Зупинка: ||Δx|| = {step:.2e} ≤ ε")
                print(f"x* ≈ ({x_new[0]:.6f}; {x_new[1]:.6f}), F* = {F(x_new):.6f}")
            return x_new, protocol, Ngrad
        x = x_new

    return x, protocol, Ngrad


# З ЛР 11 (ЗОВНІШНІЙ ШТРАФ, ВАРІАНТ 19) ДЛЯ ПОРІВНЯННЯ
def g1_ineq(x):
    return 6.0 - 2.0 * float(x[0]) + float(x[1])


def grad_g1_ineq(x):
    return np.array([-2.0, 1.0], dtype=float)


def g2_ineq(x):
    return float(x[1]) + 4.0


def grad_g2_ineq(x):
    return np.array([0.0, 1.0], dtype=float)


def fr_penalty_lab11(x_start, r, cons_list, eps_grad=0.01, max_iter=400):
    x = np.array(x_start, dtype=float)
    n_dim = len(x)
    n_f = 0
    n_g = 0

    def phi(pt):
        nonlocal n_f
        n_f += 1
        pen = sum(max(0.0, g_fn(pt)) ** 2 for g_fn, _ in cons_list)
        return F(pt) + r * pen

    def gphi(pt):
        nonlocal n_g
        n_g += 1
        v = gradF(pt)
        for g_fn, gg_fn in cons_list:
            s = max(0.0, g_fn(pt))
            if s > 0.0:
                v = v + 2.0 * r * s * gg_fn(pt)
        return v

    g = gphi(x)
    d = -g.copy()

    for k in range(max_iter):
        if np.linalg.norm(g) <= eps_grad:
            break
        if np.dot(g, d) >= 0.0:
            d = -g.copy()

        a, b = svenn_bracket(lambda h: phi(x + h * d), h0=0.0, delta=0.01)
        h_opt = golden_section(lambda h: phi(x + h * d), a, b, tol=1e-6)
        x_next = x + h_opt * d
        g_next = gphi(x_next)

        if (k + 1) % n_dim == 0:
            d = -g_next.copy()
        else:
            denom = np.dot(g, g)
            beta = np.dot(g_next, g_next) / denom if denom > 1e-30 else 0.0
            d = -g_next + beta * d

        x, g = x_next, g_next

    return x, n_f, n_g


def run_sumt_lab11_reference(x0_pt, cons_list, r0=1.0, c=10.0, eps=0.01, eps_inner=0.01):
    x_curr = np.array(x0_pt, dtype=float)
    r = float(r0)
    tot_nf = 0
    tot_ng = 0
    traj = [x_curr.copy()]
    rows = []

    for k in range(20):
        x_curr, nf, ng = fr_penalty_lab11(x_curr, r, cons_list, eps_grad=eps_inner)
        tot_nf += nf
        tot_ng += ng
        traj.append(x_curr.copy())
        viols = [max(0.0, g_fn(x_curr)) for g_fn, _ in cons_list]
        max_viol = max(viols) if viols else 0.0
        rP = r * sum(v ** 2 for v in viols)
        lam_est = [2.0 * r * v for v in viols]
        rows.append({
            "k": k + 1, "r": r, "x": x_curr.copy(),
            "F": F(x_curr), "viol": max_viol, "viols": viols,
            "rP": rP, "lam": lam_est[0] if len(lam_est) == 1 else lam_est
        })
        if rP <= eps:
            break
        r *= c

    return {
        "iters": len(rows),
        "n_f": tot_nf,
        "n_g": tot_ng,
        "x": rows[-1]["x"],
        "F": rows[-1]["F"],
        "viol": rows[-1]["viol"],
        "lam": rows[-1]["lam"],
        "traj": np.array(traj),
        "rows": rows
    }


# ЗАПУСК УСІХ ПРОГОНІВ
if __name__ == "__main__":
    x0 = np.array([-5.0, 0.0])
    x0_inside = np.array([8.0, -7.0])

    # Прогін 1: лише стіна 1 зі старту (-5; 0)
    print("=" * 78)
    print("ПРОГІН 1 · лише стіна 1 (2x1 − x2 ≥ 6), старт (−5; 0)")
    print("=" * 78)
    A1, b1 = A_full[:1], b_full[:1]
    x1, u1, prot1, nf1, ng1 = rosen_method(F, gradF, A1, b1, x0, eps=0.01, verbose=True)

    # Прогін 2: дві стіни (стіни 1 і 2) зі старту (-5; 0)
    print("\n" + "=" * 78)
    print("ПРОГІН 2 · дві стіни (стіни 1 і 2), старт (−5; 0)")
    print("=" * 78)
    A2, b2 = A_full[:2], b_full[:2]
    x2, u2, prot2, nf2, ng2 = rosen_method(F, gradF, A2, b2, x0, eps=0.01, verbose=True)

    # Прогін 3: стіни 1 і 3 зі старту (1; -4) — відпускання стіни з u < 0
    print("\n" + "=" * 78)
    print("ПРОГІН 3 · стіни 1 і 3, старт у куті (1; −4) (відпускання стіни з від'ємним u)")
    print("=" * 78)
    A_rel, b_rel = A_full[[0, 2]], b_full[[0, 2]]
    x_rel_start = np.array([1.0, -4.0])
    x3, u3, prot3, nf3, ng3 = rosen_method(F, gradF, A_rel, b_rel, x_rel_start, eps=0.01, verbose=True)

    # Прогін 4: другий старт всередині Ω у точці (8; -7)
    print("\n" + "=" * 78)
    print("ПРОГІН 4 · другий старт всередині Ω (8; −7), стіна 1")
    print("=" * 78)
    x4, u4, prot4, nf4, ng4 = rosen_method(F, gradF, A1, b1, x0_inside, eps=0.01, verbose=True)

    # Бонус: проєкція точки на коло R=4 з двох стартів
    print("\n" + "=" * 78)
    print("БОНУС · метод проєкції точки («поза колом» R=4, h=0.1)")
    print("=" * 78)
    starts_c = [np.array([-5.0, 0.0]), np.array([5.0, 0.0])]
    circle_res = []
    for st in starts_c:
        print(f"\n--- Старт ({st[0]:.1f}; {st[1]:.1f}) ---")
        xc, protc, ngc = projected_gradient_circle(
            F, gradF, st, h=0.1, R=4.0, eps=0.01, max_iter=150, verbose=True
        )
        circle_res.append((st, xc, protc, ngc))

    # Дані ЛР 11 для порівняння: 1) одне обмеження (стіна 1), 2) два обмеження (стіни 1 і 2)
    lr11_one = run_sumt_lab11_reference(x0, [(g1_ineq, grad_g1_ineq)], r0=1.0, c=10.0, eps=0.01, eps_inner=0.01)
    lr11_two = run_sumt_lab11_reference(
        x0, [(g1_ineq, grad_g1_ineq), (g2_ineq, grad_g2_ineq)], r0=1.0, c=10.0, eps=0.01, eps_inner=0.01
    )

    print("\n" + "=" * 84)
    print("ПОРІВНЯЛЬНА ТАБЛИЦЯ З ЛР 11 (одне обмеження — стіна 1)")
    print("=" * 84)
    print(f"{'Показник':<28} | {'Штраф ЛР 11':>16} | {'Розен (−5;0)':>16} | {'Розен (8;−7)':>16}")
    print("-" * 84)
    print(f"{'Зовнішніх ітерацій / кроків':<28} | {lr11_one['iters']:>16} | {len(prot1):>16} | {len(prot4):>16}")
    print(f"{'NF':<28} | {lr11_one['n_f']:>16} | {nf1:>16} | {nf4:>16}")
    print(f"{'N∇F':<28} | {lr11_one['n_g']:>16} | {ng1:>16} | {ng4:>16}")
    print(f"{'x*':<28} | ({lr11_one['x'][0]:.4f};{lr11_one['x'][1]:.4f}) | ({x1[0]:.4f};{x1[1]:.4f}) | ({x4[0]:.4f};{x4[1]:.4f})")
    print(f"{'F*':<28} | {lr11_one['F']:>16.4f} | {F(x1):>16.4f} | {F(x4):>16.4f}")
    print(f"{'Макс. порушення g(x)':<28} | {lr11_one['viol']:>16.2e} | {np.max(np.maximum(0.0, A1 @ x1 - b1)):>16.2e} | {np.max(np.maximum(0.0, A1 @ x4 - b1)):>16.2e}")
    print(f"{'λ':<28} | {lr11_one['lam']:>16.4f} | {u1[0] if len(u1)>0 else 0:>16.4f} | {u4[0] if len(u4)>0 else 0:>16.4f}")

    print("\n" + "=" * 84)
    print("ПОРІВНЯЛЬНА ТАБЛИЦЯ З ЛР 11 (два обмеження — стіни 1 і 2, старт (−5;0))")
    print("=" * 84)
    u2_str = f"({u2[0]:.2f};{u2[1]:.2f})" if u2 is not None and len(u2) == 2 else "—"
    lam11_2_str = f"({lr11_two['lam'][0]:.2f};{lr11_two['lam'][1]:.2f})" if isinstance(lr11_two['lam'], list) else f"{lr11_two['lam']:.4f}"
    print(f"{'Показник':<32} | {'Штраф ЛР 11':>22} | {'Розен (−5;0)':>22}")
    print("-" * 84)
    print(f"{'Зовнішніх ітерацій / кроків':<32} | {lr11_two['iters']:>22} | {len(prot2):>22}")
    print(f"{'NF':<32} | {lr11_two['n_f']:>22} | {nf2:>22}")
    print(f"{'N∇F':<32} | {lr11_two['n_g']:>22} | {ng2:>22}")
    print(f"{'x*':<32} | ({lr11_two['x'][0]:.4f};{lr11_two['x'][1]:.4f}) | ({x2[0]:.4f};{x2[1]:.4f})")
    print(f"{'F*':<32} | {lr11_two['F']:>22.4f} | {F(x2):>22.4f}")
    print(f"{'Макс. порушення g(x)':<32} | {lr11_two['viol']:>22.2e} | {np.max(np.maximum(0.0, A2 @ x2 - b2)):>22.2e}")
    print(f"{'λ':<32} | {lam11_2_str:>22} | {u2_str:>22}")

    # Графіки
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.5))

    ax = axes[0]
    xs = np.linspace(-6, 9, 450)
    ys = np.linspace(-9, 4, 450)
    X1, X2 = np.meshgrid(xs, ys)
    Z = 4.0 * X1**2 + 2.0 * X2**2 + 2.0 * X1 * X2 + 2.0 * X1 - 10.0 * X2

    cs = ax.contour(X1, X2, Z, levels=24, colors="steelblue", alpha=0.55, linewidths=0.85)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.0f")

    lx = np.linspace(-6, 9, 300)
    ax.plot(lx, 2.0 * lx - 6.0, "g-", lw=2.2, label="2x₁ − x₂ = 6 (стіна 1)")
    ax.axhline(-4.0, color="darkorange", lw=2.0, label="x₂ = −4 (стіна 2)")
    ax.axvline(1.0, color="purple", lw=1.6, ls=":", label="x₁ = 1 (стіна 3)")

    feas = ((2.0 * X1 - X2) >= 6.0) & (X2 <= -4.0)
    ax.contourf(X1, X2, feas.astype(int), levels=[0.5, 1.5], colors=["#c8f7c5"], alpha=0.28)

    def plot_traj(prot, color, label, marker="o", ls="-", lw=1.8):
        pts = np.array([r["x"] for r in prot])
        ax.plot(pts[:, 0], pts[:, 1], marker=marker, linestyle=ls, color=color, lw=lw, ms=5, label=label)

    plot_traj(prot1, "crimson", "Розен · (−5;0), стіна 1", marker="o", ls="-")
    plot_traj(prot4, "darkviolet", "Розен · (8;−7)", marker="s", ls="-")
    if len(prot2) > 0:
        plot_traj(prot2, "navy", "Розен · 2 стіни", marker="^", ls="-")
    if len(prot3) > 0:
        plot_traj(prot3, "teal", "Розен · відпускання", marker="d", ls="-")

    traj_11 = lr11_one["traj"]
    ax.plot(traj_11[:, 0], traj_11[:, 1], "o--", color="dodgerblue", lw=1.6, ms=4.5, label="ЛР 11 · штраф x(r) (1 стіна)")

    ax.scatter([x0[0]], [x0[1]], c="k", s=70, zorder=5, label="x₀ = (−5;0)")
    ax.scatter([x0_inside[0]], [x0_inside[1]], c="gray", s=60, zorder=5, marker="s", label="старт (8;−7)")
    ax.scatter([x_star_1[0]], [x_star_1[1]], c="lime", s=90, zorder=6, edgecolors="k", label="x* (1 стіна)")
    ax.scatter([x2[0]], [x2[1]], c="gold", s=90, zorder=6, edgecolors="k", label="x* (2 стіни)")

    ax.set_xlim(-6, 9)
    ax.set_ylim(-9, 3)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("Метод Розена vs ЛР 11 · варіант 19")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.2)

    ax = axes[1]
    cs2 = ax.contour(X1, X2, Z, levels=22, colors="steelblue", alpha=0.55, linewidths=0.85)
    ax.clabel(cs2, inline=True, fontsize=7, fmt="%.0f")

    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(4.0 * np.cos(theta), 4.0 * np.sin(theta), "g-", lw=2.4, label="x₁² + x₂² = 16")

    feas_c = (X1**2 + X2**2) >= 16.0
    ax.contourf(X1, X2, feas_c.astype(int), levels=[0.5, 1.5], colors=["#c8f7c5"], alpha=0.28)

    colors_c = ["crimson", "darkorange"]
    for idx, (st, xc, protc, _) in enumerate(circle_res):
        pts = np.array([r["x"] for r in protc] + [xc])
        ax.plot(pts[:, 0], pts[:, 1], "o-", color=colors_c[idx], lw=1.7, ms=4,
                label=f"Старт ({st[0]:.0f};{st[1]:.0f}) → F={F(xc):.2f}")
        ax.scatter([st[0]], [st[1]], c=colors_c[idx], s=55, zorder=5)

    ax.set_xlim(-7, 7)
    ax.set_ylim(-7, 5)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("Бонус: проєкція точки · «поза колом» R=4, h=0.1")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()
