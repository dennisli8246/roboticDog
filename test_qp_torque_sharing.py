import numpy as np
import osqp
from scipy import sparse

# ==============================================================================
# 1. 機器人幾何與動力學參數設定 (可依實際 URDF 尺寸修改)
# ==============================================================================
MASS = 60.0          # 機身總質量 (kg)
GRAVITY = 9.81       # 重力加速度 (m/s^2)
MU = 0.4             # 地面保守摩擦係數
FZ_MIN = 5.0         # 單腿最小垂直支撐力 (N)
FZ_MAX = 250.0       # 單腿最大垂直支撐力 (N)
TAU_LIMIT = 15.0     # 馬達硬性扭力安全上限 (N*m)

# 連桿長度 (m)
L_HIP = 0.085        # 側擺軸 (Abduction) 到大腿軸 (Hip Pitch) 的 Y 向偏置
L_THIGH = 0.21       # 大腿長度
L_CALF = 0.21        # 小腿長度

# 四條腿肩關節相對於機身質心 (CoM) 的安裝位置 [x, y, z] (m)
# 順序: 0:FL (前左), 1:FR (前右), 2:RL (後左), 3:RR (後右)
HIP_OFFSETS = np.array([
    [ 0.22,  0.08, 0.0],  # FL
    [ 0.22, -0.08, 0.0],  # FR
    [-0.22,  0.08, 0.0],  # RL
    [-0.22, -0.08, 0.0],  # RR
])
LEG_SIGNS = [1.0, -1.0, 1.0, -1.0]  # 左腿 +1, 右腿 -1


def compute_leg_kinematics(q: np.ndarray, leg_idx: int):
    """
    計算單腿在機身座標系下的足端相對於質心位置 r_i (3,) 與 3x3 雅可比矩陣 J_i
    關節角定義 q = [q_abd, q_hip, q_knee] (rad)
    """
    q1, q2, q3 = q
    side = LEG_SIGNS[leg_idx]
    l1 = side * L_HIP
    l2 = L_THIGH
    l3 = L_CALF

    s1, c1 = np.sin(q1), np.cos(q1)
    s2, c2 = np.sin(q2), np.cos(q2)
    s23, c23 = np.sin(q2 + q3), np.cos(q2 + q3)

    # 相對於肩關節 (Abduction 軸心) 的足端位置 p_hip
    px = -l2 * s2 - l3 * s23
    py = l1 * c1 + (l2 * c2 + l3 * c23) * s1
    pz = l1 * s1 - (l2 * c2 + l3 * c23) * c1
    p_hip = np.array([px, py, pz])

    # 相對於機身質心 (CoM) 的位置向量 r_i
    r_i = HIP_OFFSETS[leg_idx] + p_hip

    # 解析 3x3 雅可比矩陣 J_i = d(p_hip) / dq
    J = np.zeros((3, 3))
    # d/dq1
    J[0, 0] = 0.0
    J[1, 0] = -l1 * s1 + (l2 * c2 + l3 * c23) * c1
    J[2, 0] =  l1 * c1 + (l2 * c2 + l3 * c23) * s1
    # d/dq2
    J[0, 1] = -l2 * c2 - l3 * c23
    J[1, 1] = -(l2 * s2 + l3 * s23) * s1
    J[2, 1] =  (l2 * s2 + l3 * s23) * c1
    # d/dq3
    J[0, 2] = -l3 * c23
    J[1, 2] = -l3 * s23 * s1
    J[2, 2] =  l3 * s23 * c1

    return r_i, J


def skew_symmetric(r: np.ndarray) -> np.ndarray:
    """生成 3D 向量的反對稱外積矩陣 [r]_x"""
    return np.array([
        [   0.0, -r[2],  r[1]],
        [  r[2],   0.0, -r[0]],
        [ -r[1],  r[0],   0.0]
    ])


def solve_12dof_qp(q_all: np.ndarray, w_peak: float = 50.0, w_knee: float = 1.0):
    """
    組裝並求解 13 變數 (12 GRF + 1 Min-Max s) 與 57 條約束的 QP 問題
    """
    # 1. 計算四條腿的 r_i 與全機 12x12 雅可比矩陣 J_all
    J_blocks = []
    A_dyn = np.zeros((6, 12))

    for i in range(4):
        r_i, J_i = compute_leg_kinematics(q_all[i], i)
        J_blocks.append(J_i)
        A_dyn[0:3, 3*i:3*(i+1)] = np.eye(3)
        A_dyn[3:6, 3*i:3*(i+1)] = skew_symmetric(r_i)

    J_all = sparse.block_diag(J_blocks).toarray()  # 12x12
    J_all_T = J_all.T

    # 2. 期望機身合力與合力矩 b_des (靜態/準靜態抵消重力)
    b_des = np.array([0.0, 0.0, MASS * GRAVITY, 0.0, 0.0, 0.0])

    # 3. 目標函數矩陣 H (13x13) 與向量 g (13,)
    Q_mat = np.diag([1e5, 1e5, 1e5, 1e5, 1e5, 1e5])  # 機身平衡高權重
    # W_tau 對角陣: 順序為 [Abd, Hip, Knee] x 4
    w_leg = [1.0, 1.0, w_knee]
    W_tau = np.diag(w_leg * 4)
    alpha = 1e-2

    H_FF = A_dyn.T @ Q_mat @ A_dyn + J_all @ W_tau @ J_all_T + alpha * np.eye(12)
    H = np.zeros((13, 13))
    H[0:12, 0:12] = H_FF
    H[12, 12] = 1e-6  # 確保嚴格半正定

    g = np.zeros(13)
    g[0:12] = -A_dyn.T @ Q_mat @ b_des
    g[12] = w_peak

    # 4. 約束矩陣 A_ineq (57x13) 與上下界 l, u (57,)
    # (A) 摩擦錐與單向支撐力 (20x13)
    C_single = np.array([
        [ 1.0,  0.0, -MU],
        [ 1.0,  0.0,  MU],
        [ 0.0,  1.0, -MU],
        [ 0.0,  1.0,  MU],
        [ 0.0,  0.0, 1.0]
    ])
    C_all = sparse.block_diag([C_single] * 4).toarray()  # 20x12
    A_fric = np.hstack([C_all, np.zeros((20, 1))])

    l_fric = np.tile([-osqp.constant('OSQP_INFTY'), 0.0, -osqp.constant('OSQP_INFTY'), 0.0, FZ_MIN], 4)
    u_fric = np.tile([0.0, osqp.constant('OSQP_INFTY'), 0.0, osqp.constant('OSQP_INFTY'), FZ_MAX], 4)

    # (B) Min-Max 上界約束: -J^T * F - s <= 0  (12x13)
    A_mm_upper = np.hstack([-J_all_T, -np.ones((12, 1))])
    l_mm_upper = np.full(12, -osqp.constant('OSQP_INFTY'))
    u_mm_upper = np.zeros(12)

    # (C) Min-Max 下界約束: -J^T * F + s >= 0  (12x13)
    A_mm_lower = np.hstack([-J_all_T, np.ones((12, 1))])
    l_mm_lower = np.zeros(12)
    u_mm_lower = np.full(12, osqp.constant('OSQP_INFTY'))

    # (D) 硬性扭力上限: -tau_limit <= -J^T * F <= tau_limit  (12x13)
    A_lim = np.hstack([-J_all_T, np.zeros((12, 1))])
    l_lim = np.full(12, -TAU_LIMIT)
    u_lim = np.full(12,  TAU_LIMIT)

    # (E) s 變數範圍: 0 <= s <= tau_limit  (1x13)
    A_s = np.zeros((1, 13))
    A_s[0, 12] = 1.0
    l_s = np.array([0.0])
    u_s = np.array([TAU_LIMIT])

    # 垂直堆疊所有約束
    A_ineq = np.vstack([A_fric, A_mm_upper, A_mm_lower, A_lim, A_s])
    l = np.concatenate([l_fric, l_mm_upper, l_mm_lower, l_lim, l_s])
    u = np.concatenate([u_fric, u_mm_upper, u_mm_lower, u_lim, u_s])

    # 5. 建立並求解 OSQP
    prob = osqp.OSQP()
    prob.setup(
        P=sparse.csc_matrix(H),
        q=g,
        A=sparse.csc_matrix(A_ineq),
        l=l,
        u=u,
        verbose=False,
        eps_abs=1e-6,
        eps_rel=1e-6
    )
    res = prob.solve()

    if res.info.status != 'solved':
        raise RuntimeError(f"QP 求解失敗，狀態: {res.info.status}")

    F_opt = res.x[0:12]
    s_opt = res.x[12]
    tau_ff = -J_all_T @ F_opt
    net_wrench = A_dyn @ F_opt

    return F_opt, tau_ff, s_opt, net_wrench, res.info.run_time * 1000.0


def print_comparison(q_all: np.ndarray, pose_name: str):
    print("=" * 72)
    print(f"測試構型: {pose_name}")
    print("=" * 72)

    # 對照組 A: 傳統 L2 最小總功耗 (w_peak = 0, w_knee = 1.0)
    F_a, tau_a, _, wrench_a, time_a = solve_12dof_qp(q_all, w_peak=0.0, w_knee=1.0)
    # 實驗組 B: Min-Max 峰值抑制 + 膝關節加權 (w_peak = 50.0, w_knee = 2.0)
    F_b, tau_b, s_b, wrench_b, time_b = solve_12dof_qp(q_all, w_peak=50.0, w_knee=2.0)

    leg_names = ["FL (前左)", "FR (前右)", "RL (後左)", "RR (後右)"]
    joint_names = ["Abd (側擺)", "Hip (大腿)", "Knee(小腿)"]

    print(f"{'腿別':<10} | {'關節':<10} | {'傳統 L2 扭力 (N·m)':>18} | {'Min-Max 均分扭力 (N·m)':>22}")
    print("-" * 72)
    for i in range(4):
        for j in range(3):
            idx = 3 * i + j
            print(f"{leg_names[i]:<10} | {joint_names[j]:<10} | {tau_a[idx]:>18.3f} | {tau_b[idx]:>22.3f}")
        print("-" * 72)

    max_a = np.max(np.abs(tau_a))
    max_b = np.max(np.abs(tau_b))
    reduction = (max_a - max_b) / max_a * 100.0

    print(f"最大單軸扭力峰值 : 傳統 L2 = {max_a:.3f} N·m  -->  Min-Max = {max_b:.3f} N·m (峰值下降 {reduction:.1f}%)")
    print(f"單次求解耗時     : 傳統 L2 = {time_a:.3f} ms   -->  Min-Max = {time_b:.3f} ms")
    print(f"機身合力 Fz 驗證 : 目標 = {MASS*GRAVITY:.2f} N, 實際輸出 = {wrench_b[2]:.2f} N\n")


if __name__ == "__main__":
    # 測試 1: 半蹲準備站起姿態 (大彎曲角，膝關節力臂最大，微幅外展 0.15 rad 讓側擺軸介入)
    q_crouch = np.array([
        [ 0.15,  1.15, -2.25],  # FL
        [-0.15,  1.15, -2.25],  # FR
        [ 0.15,  1.15, -2.25],  # RL
        [-0.15,  1.15, -2.25],  # RR
    ])
    print_comparison(q_crouch, "半蹲起身過渡姿態 (低姿態高負載)")

    # 測試 2: 標準站立姿態
    q_stand = np.array([
        [ 0.12,  0.75, -1.50],  # FL
        [-0.12,  0.75, -1.50],  # FR
        [ 0.12,  0.75, -1.50],  # RL
        [-0.12,  0.75, -1.50],  # RR
    ])
    print_comparison(q_stand, "標準站立姿態")