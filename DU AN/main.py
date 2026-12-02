import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

st.set_page_config(page_title="Tính toán dầm ngàm hai đầu", layout="wide")
st.title("Phân tích Dầm ngàm hai đầu (Phần tử Beam 2D)")
st.caption("Mô hình FEM 2D – Lực tập trung di chuyển, biểu đồ V/M và Đường ảnh hưởng")

# --- CỘT NHẬP THÔNG SỐ BÊN TRÁI ---
with st.sidebar:
    st.header("1. Thông số hình học & vật liệu")
    L = st.number_input("Chiều dài nhịp L (m)", min_value=1.0, max_value=50.0, value=6.0, step=0.5)
    b = st.number_input("Bề rộng tiết diện b (m)", min_value=0.10, max_value=3.0, value=0.30, step=0.05)
    h = st.number_input("Chiều cao tiết diện h (m)", min_value=0.10, max_value=5.0, value=0.50, step=0.05)
    fc_mpa = st.number_input("Cường độ bê tông f'c (MPa)", min_value=15.0, max_value=100.0, value=30.0, step=5.0)

    st.header("2. Tải trọng & Mặt cắt kiểm tra")
    P_kn = st.number_input("Lực tập trung P (kN)", min_value=1.0, max_value=2000.0, value=100.0, step=10.0)
    xp_snapshot = st.slider("Vị trí đặt lực P tức thời x_p (m)", 0.0, float(L), float(L) / 2.0, step=0.1)
    x0_sec = st.slider("Mặt cắt vẽ ĐAH nội lực x_0 (m)", 0.0, float(L), float(L) / 2.0, step=0.1)
    n_elem = st.slider("Số phần tử chia lưới (n_elem)", 10, 80, 40, step=2)


def build_fixed_fixed_beam(L, b, h, fc_mpa, n_elem):
    Ec_mpa = 4700.0 * np.sqrt(fc_mpa)
    E = Ec_mpa * 1e6
    A = b * h
    I = (b * h**3) / 12.0
    EI = E * I

    n_nodes = n_elem + 1
    dof = 2 * n_nodes
    le = L / n_elem
    x_nodes = np.linspace(0.0, L, n_nodes)

    K_global = np.zeros((dof, dof))
    k_elem = (EI / le**3) * np.array([
        [12.0,       6.0 * le,  -12.0,       6.0 * le],
        [6.0 * le,   4.0 * le**2, -6.0 * le,   2.0 * le**2],
        [-12.0,     -6.0 * le,   12.0,      -6.0 * le],
        [6.0 * le,   2.0 * le**2, -6.0 * le,   4.0 * le**2]
    ])

    for e in range(n_elem):
        idx = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
        for i in range(4):
            for j in range(4):
                K_global[idx[i], idx[j]] += k_elem[i, j]

    fixed_dofs = [0, 1, 2 * (n_nodes - 1), 2 * (n_nodes - 1) + 1]
    free_dofs = [i for i in range(dof) if i not in fixed_dofs]
    K_ff = K_global[np.ix_(free_dofs, free_dofs)]
    return Ec_mpa, A, I, EI, x_nodes, le, k_elem, K_global, K_ff, free_dofs


def solve_point_load_at_xp(x_p, P_kn, x_nodes, le, k_elem, K_global, K_ff, free_dofs):
    L = x_nodes[-1]
    n_elem = len(x_nodes) - 1
    dof = 2 * len(x_nodes)
    P = P_kn * 1e3

    if x_p <= 0.0:
        e_idx, xi = 0, 0.0
    elif x_p >= L:
        e_idx, xi = n_elem - 1, 1.0
    else:
        e_idx = min(int(x_p // le), n_elem - 1)
        xi = (x_p - x_nodes[e_idx]) / le

    N1 = 1.0 - 3.0 * xi**2 + 2.0 * xi**3
    N2 = (xi - 2.0 * xi**2 + xi**3) * le
    N3 = 3.0 * xi**2 - 2.0 * xi**3
    N4 = (-xi**2 + xi**3) * le
    fe_equiv = -P * np.array([N1, N2, N3, N4])

    F_global = np.zeros(dof)
    idx_e = [2 * e_idx, 2 * e_idx + 1, 2 * (e_idx + 1), 2 * (e_idx + 1) + 1]
    for i in range(4):
        F_global[idx_e[i]] += fe_equiv[i]

    u = np.zeros(dof)
    u[free_dofs] = np.linalg.solve(K_ff, F_global[free_dofs])
    R_raw = K_global @ u - F_global

    V_A_kn = R_raw[0] / 1e3
    M_A_knm = -R_raw[1] / 1e3
    V_B_kn = R_raw[-2] / 1e3
    M_B_knm = R_raw[-1] / 1e3

    x_mid = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    V_elem_kn = np.zeros(n_elem)
    M_mid_knm = np.zeros(n_elem)

    for e in range(n_elem):
        idx = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
        fe_local = k_elem @ u[idx]
        V_elem_kn[e] = fe_local[0] / 1e3
        M_mid_knm[e] = 0.5 * (-fe_local[1] / 1e3 + fe_local[3] / 1e3)

    v_nodes_mm = u[0::2] * 1e3
    return np.array([V_A_kn, M_A_knm, V_B_kn, M_B_knm]), x_mid, V_elem_kn, M_mid_knm, v_nodes_mm


# --- TÍNH TOÁN ---
Ec_mpa, A, I, EI, x_nodes, le, k_elem, K_global, K_ff, free_dofs = build_fixed_fixed_beam(
    L, b, h, fc_mpa, n_elem
)
x_mid = 0.5 * (x_nodes[:-1] + x_nodes[1:])
sec_idx = int(np.argmin(np.abs(x_mid - x0_sec)))
x0_actual = x_mid[sec_idx]

n_load_pos = 101
xp_grid = np.linspace(0.0, L, n_load_pos)

ilah_VA, ilah_MA, ilah_VB, ilah_MB, ilah_V_sec, ilah_M_sec = [np.zeros(n_load_pos) for _ in range(6)]
V_all = np.zeros((n_load_pos, n_elem))
M_all = np.zeros((n_load_pos, n_elem))

for k, xp in enumerate(xp_grid):
    R_u, _, V_u, M_u, _ = solve_point_load_at_xp(xp, 1.0, x_nodes, le, k_elem, K_global, K_ff, free_dofs)
    ilah_VA[k], ilah_MA[k], ilah_VB[k], ilah_MB[k] = R_u
    ilah_V_sec[k] = V_u[sec_idx]
    ilah_M_sec[k] = M_u[sec_idx]

    _, _, V_p, M_p, _ = solve_point_load_at_xp(xp, P_kn, x_nodes, le, k_elem, K_global, K_ff, free_dofs)
    V_all[k, :] = V_p
    M_all[k, :] = M_p

V_max_env, V_min_env = np.max(V_all, axis=0), np.min(V_all, axis=0)
M_max_env, M_min_env = np.max(M_all, axis=0), np.min(M_all, axis=0)
R_snap, _, V_snap, M_snap, v_snap_mm = solve_point_load_at_xp(
    xp_snapshot, P_kn, x_nodes, le, k_elem, K_global, K_ff, free_dofs
)

# --- HIỂN THỊ THÔNG SỐ TÓM TẮT ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mô đun đàn hồi Ec", f"{Ec_mpa:,.0f} MPa")
c2.metric("Độ cứng uốn EI", f"{EI/1e6:,.2f} MN.m²")
c3.metric("Độ võng lớn nhất (tại x_p)", f"{np.min(v_snap_mm):.3f} mm")
c4.metric("Phản lực ngàm A (V_A / M_A)", f"{R_snap[0]:.1f} kN / {R_snap[1]:.1f} kN.m")

# --- VẼ BIỂU ĐỒ ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Biểu đồ Lực cắt V & Mô men M")
    fig2, axes2 = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    axes2[0].fill_between(x_mid, V_min_env, V_max_env, alpha=0.22, label="Bao lực cắt (P chạy)")
    axes2[0].step(x_mid, V_snap, where="mid", linewidth=2, label=f"V khi P ở x_p = {xp_snapshot:.2f} m")
    axes2[0].axhline(0, color="black", linewidth=0.8)
    axes2[0].set_ylabel("Lực cắt V (kN)")
    axes2[0].legend()
    axes2[0].grid(True, linestyle=":", alpha=0.6)

    axes2[1].fill_between(x_mid, M_min_env, M_max_env, alpha=0.22, label="Bao mô men (P chạy)")
    axes2[1].plot(x_mid, M_snap, linewidth=2, label=f"M khi P ở x_p = {xp_snapshot:.2f} m")
    axes2[1].axhline(0, color="black", linewidth=0.8)
    axes2[1].set_ylabel("Mô men M (kN.m)")
    axes2[1].set_xlabel("Vị trí dọc trục dầm x (m)")
    axes2[1].legend()
    axes2[1].grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig2)

with col_right:
    st.subheader(f"Đường ảnh hưởng (ĐAH) tại x0 ≈ {x0_actual:.2f} m")
    fig1, axes1 = plt.subplots(3, 1, figsize=(7, 6.5), sharex=True)
    axes1[0].plot(xp_grid, ilah_VA, label="ĐAH V_A", linewidth=2)
    axes1[0].plot(xp_grid, ilah_VB, label="ĐAH V_B", linewidth=2, linestyle="--")
    axes1[0].axhline(0, color="black", linewidth=0.8)
    axes1[0].set_ylabel("ĐAH V gối")
    axes1[0].legend()
    axes1[0].grid(True, linestyle=":", alpha=0.6)

    axes1[1].plot(xp_grid, ilah_MA, label="ĐAH M_A", linewidth=2)
    axes1[1].plot(xp_grid, ilah_MB, label="ĐAH M_B", linewidth=2, linestyle="--")
    axes1[1].axhline(0, color="black", linewidth=0.8)
    axes1[1].set_ylabel("ĐAH M gối (m)")
    axes1[1].legend()
    axes1[1].grid(True, linestyle=":", alpha=0.6)

    axes1[2].plot(xp_grid, ilah_V_sec, label=f"ĐAH V tại x0", linewidth=2)
    axes1[2].plot(xp_grid, ilah_M_sec, label=f"ĐAH M tại x0", linewidth=2, linestyle="--")
    axes1[2].axhline(0, color="black", linewidth=0.8)
    axes1[2].set_ylabel("ĐAH Nội lực")
    axes1[2].set_xlabel("Vị trí lực đơn vị x_p (m)")
    axes1[2].legend()
    axes1[2].grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig1)