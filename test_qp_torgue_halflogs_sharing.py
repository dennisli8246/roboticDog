import numpy as np
import osqp
from scipy import sparse

# ==============================================================================
# 1. 單側兩腳 (FL + RL) 參數設定
# ==============================================================================
MASS_HALF = 30.0      # 單側承重：整機質量的一半 (kg)
GRAVITY = 9.81
MU = 0.4             # 摩擦係數
FZ_MIN = 5.0
FZ_MAX = 250.0
TAU_LIMIT = 18.0

L_HIP = 0.085
L_THIGH = 0.21
L_CALF = 0.21

# 僅取左側兩條腿: 0:FL (前左), 1:RL (後左)
HIP_OFFSETS_LEFT = np.array([
    [ 0.22,  0.08, 0.0],  # FL
    [-0.22,  0.08, 0.0],  # RL
])


def compute_left_leg_kinematics(q: np.ndarray, leg_idx: int):
    """計算單條左腿的足端相對於質心位置 r_i 與 3x3 雅可比矩陣 J_i"""
    q1, q2, q3 = q
    l1 = L_HIP  # 左側固定為 +1
    l2, l3 = L_THIGH, L_CALF

    s1, c1 = np.sin(q1), np.cos(q1)
    s2, c2 = np.sin(q2), np.cos(q2)
    s23, c23 = np.sin(q2 + q3), np.cos(q2 + q3)

    p_hip = np.array([
        -l2 * s2 - l3 * s23,
        l1 * c1 + (l2 * c2 + l3 * c23) * s1,
        l1 * s1 - (l2 * c2 + l3 * c23) * c1
    ])
    r_i = HIP_OFFSETS_LEFT[leg_idx] + p_hip

    J = np.zeros((3, 3))
    J[1, 0] = -l1 * s1 + (l2 * c2 + l3 * c23) * c1
    J[2, 0] =  l1 * c1 + (l2 * c2 + l3 * c23) * s1
    J[0, 1] = -l2 * c2 - l3 * c23
    J[1, 1] = -(l2 * s2 + l3 * s23) * s1
    J[2, 1] =  (l2 * s2 + l3 * s23) * c1
    J[0, 2] = -l3 * c23
    J[1, 2] = -l3 * s23 * s1
    J[2, 2] =  l3 * s23 * c1

    return r_i, J


def solve_6dof_sagittal_qp(q_left: np.ndarray, w_peak: float = 50.0, w_knee: float = 2.0):
    """
    求解單側 2 條腿 (6 軸) 的矢狀面 QP 扭力分配
    決策變數 x = [F_FL(3), F_RL(3), s(1)] in R^7
    """
    J_blocks = []
    # 矢狀面動力學映射矩陣 A_sag (3x6): 對應 [Fx_total, Fz_total, Torque_pitch]
    A_sag = np.zeros((3, 6))

    for i in range(2):
        r_i, J_i = compute_left_leg_kinematics(q_left[i], i)
        J_blocks.append(J_i)
        # Fx 總和, Fz 總和, Pitch 力矩 (r_z * Fx - r_x * Fz)
        A_sag[0, 3*i : 3*(i+1)] = [1.0, 0.0, 0.0]
        A_sag[1, 3*i : 3*(i+1)] = [0.0, 0.0, 1.0]
        A_sag[2, 3*i : 3*(i+1)] = [r_i[2], 0.0, -r_i[0]]

    J_all = sparse.block_diag(J_blocks).toarray()  # 6x6
    J_all_T = J_all.T

    # 期望矢狀面合力與力矩: [Fx=0, Fz=M_half*g, Pitch=0]
    b_des = np.array([0.0, MASS_HALF * GRAVITY, 0.0])

    Q_mat = np.diag([1e5, 1e5, 1e5])
    W_tau = np.diag([1.0, 1.0, w_knee] * 2)
    alpha = 1e-2

    H_FF = A_sag.T @ Q_mat @ A_sag + J_all @ W_tau @ J_all_T + alpha * np.eye(6)
    H = np.zeros((7, 7))
    H[0:6, 0:6] = H_FF
    H[6, 6] = 1e-6

    g = np.zeros(7)
    g[0:6] = -A_sag.T @ Q_mat @ b_des
    g[6] = w_peak

    # 約束矩陣 (29x7): 單側模型鎖定 Fy = 0, 僅開放 X-Z 平面摩擦錐
    INF = osqp.constant('OSQP_INFTY')
    C_single = np.array([
        [ 1.0, 0.0, -MU],   # Fx - mu*Fz <= 0
        [ 1.0, 0.0,  MU],   # Fx + mu*Fz >= 0
        [ 0.0, 1.0, 0.0],   # Fy == 0 (無對側腿支撐，不產生側向內力)
        [ 0.0, 0.0, 1.0],   # Fz_min <= Fz <= Fz_max
    ])
    C_all = sparse.block_diag([C_single] * 2).toarray()  # 8x6
    A_fric = np.hstack([C_all, np.zeros((8, 1))])
    l_fric = np.tile([-INF, 0.0, 0.0, FZ_MIN], 2)
    u_fric = np.tile([0.0, INF, 0.0, FZ_MAX], 2)

    # Min-Max 上下界與硬性扭力上限 (各 6 列)
    A_mm_up = np.hstack([-J_all_T, -np.ones((6, 1))])
    A_mm_lo = np.hstack([-J_all_T,  np.ones((6, 1))])
    A_lim   = np.hstack([-J_all_T,  np.zeros((6, 1))])

    A_s = np.zeros((1, 7))
    A_s[0, 6] = 1.0

    A_ineq = np.vstack([A_fric, A_mm_up, A_mm_lo, A_lim, A_s])
    l = np.concatenate([l_fric, np.full(6, -INF), np.zeros(6), np.full(6, -TAU_LIMIT), [0.0]])
    u = np.concatenate([u_fric, np.zeros(6), np.full(6, INF), np.full(6, TAU_LIMIT), [TAU_LIMIT]])

    prob = osqp.OSQP()
    prob.setup(P=sparse.csc_matrix(H), q=g, A=sparse.csc_matrix(A_ineq), l=l, u=u, verbose=False)
    res = prob.solve()

    F_opt = res.x[0:6]
    tau_ff = -J_all_T @ F_opt
    return F_opt, tau_ff, res.x[6]


if __name__ == "__main__":
    # 半蹲起身姿態: [Abd, Hip, Knee]
    q_crouch_left = np.array([
        [0.0, 1.15, -2.25],  # FL
        [0.0, 1.15, -2.25],  # RL
    ])

    F_l2, tau_l2, _ = solve_6dof_sagittal_qp(q_crouch_left, w_peak=0.0, w_knee=1.0)
    F_mm, tau_mm, s_mm = solve_6dof_sagittal_qp(q_crouch_left, w_peak=50.0, w_knee=2.0)

    names = ["FL Abd", "FL Hip", "FL Knee", "RL Abd", "RL Hip", "RL Knee"]
    print(f"{'關節':<10} | {'傳統 L2 扭力 (N·m)':>18} | {'Min-Max 均分扭力 (N·m)':>22}")
    print("-" * 58)
    for idx, name in enumerate(names):
        print(f"{name:<10} | {tau_l2[idx]:>18.3f} | {tau_mm[idx]:>22.3f}")

    print("-" * 58)
    print(f"最大單軸峰值 : {np.max(np.abs(tau_l2)):.3f} N·m  -->  {np.max(np.abs(tau_mm)):.3f} N·m")
    print(f"足端水平對頂力 Fx : FL = {F_mm[0]:.2f} N, RL = {F_mm[3]:.2f} N (前後互相抵消)")