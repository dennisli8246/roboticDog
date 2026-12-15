# %%
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def mdh_transform(a_prev, alpha_prev, d, theta):
    ca, sa = sp.cos(alpha_prev), sp.sin(alpha_prev)
    ct, st = sp.cos(theta), sp.sin(theta)
    return sp.Matrix([
        [ct,      -st,     0,   a_prev],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca,  d * ca],
        [0,       0,       0,   1],
    ])

def wrap_to_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class SingleLegKinematics:
    def __init__(self, params_dict, joint_bounds=None, th1_expr=None, D_expr=None, E_expr=None):
        self.params_dict = dict(params_dict)
        self.joint_bounds = joint_bounds or [(-0.6, 0.6), (-2.2, 1.2), (-2.6, 0.4)]

        b, h, w, L1, L2, L3 = sp.symbols("b h w L1 L2 L3", positive=True)
        th1, th2, th3 = sp.symbols("theta1 theta2 theta3", real=True)
        px, py, pz = sp.symbols("px py pz", real=True)
        q_sym = sp.Matrix([th1, th2, th3])

        Tb0 = mdh_transform(b,  0,           -h, sp.rad(90))
        T01 = mdh_transform(-w, -sp.rad(90), 0,  th1 + sp.rad(90))
        T12 = mdh_transform(L1, -sp.rad(90), 0,  th2)
        T23 = mdh_transform(L2, 0,           0,  th3)
        T34 = mdh_transform(L3, 0,           0,  0)

        T_b0 = Tb0
        T_b1 = sp.simplify(T_b0 * T01)
        T_b2 = sp.simplify(T_b1 * T12)
        T_b3 = sp.simplify(T_b2 * T23)
        T_b4 = sp.simplify(T_b3 * T34)

        p_foot = T_b4[:3, 3]
        J_v = sp.simplify(p_foot.jacobian(q_sym))

        pts_expr = sp.Matrix.hstack(
            sp.Matrix([0, 0, 0]),
            T_b1[:3, 3],
            T_b2[:3, 3],
            T_b3[:3, 3],
            p_foot,
        )
        # Stack 3x3 rotation matrices for {b}, {1}, {2}, {3}, {4} (Foot) -> shape 3 x 15
        rots_expr = sp.Matrix.hstack(
            sp.eye(3),
            T_b1[:3, :3],
            T_b2[:3, :3],
            T_b3[:3, :3],
            T_b4[:3, :3],
        )
        # 預設逆運動學符號式（只依賴 px, py, pz, theta1 與機構參數，不含 theta2, theta3）
        # 由 p_foot_b 結構：
        #   px - b = (L1 + L2*cos(th2) + L3*cos(th2+th3)) * cos(th1)
        #   pz + h = -(L1 + L2*cos(th2) + L3*cos(th2+th3)) * sin(th1)
        #   py + w = -(L2*sin(th2) + L3*sin(th2+th3))
        if th1_expr is None:
            th1_expr = sp.atan2(-(pz + h), px - b)
        if D_expr is None or E_expr is None:
            r_hip_xz = (px - b) * sp.cos(th1) - (pz + h) * sp.sin(th1)
            D_expr = sp.simplify(r_hip_xz - L1)       # = L2*cos(th2) + L3*cos(th2+th3)
            E_expr = sp.simplify(-(py + w))           # = L2*sin(th2) + L3*sin(th2+th3)

        D_sym, E_sym, K_sym, S_sym = sp.symbols("D E K S", real=True)
        denom = sp.Max(K_sym**2 + S_sym**2, sp.Float(1e-30))
        th2_expr = sp.atan2(
            sp.simplify((E_sym * K_sym - D_sym * S_sym) / denom),
            sp.simplify((D_sym * K_sym + E_sym * S_sym) / denom),
        )

        all_syms = (
            p_foot.free_symbols
            | J_v.free_symbols
            | pts_expr.free_symbols
            | rots_expr.free_symbols
            | th1_expr.free_symbols
            | D_expr.free_symbols
            | E_expr.free_symbols
            | {px, py, pz}
        )
        sym_by_name = {s.name: s for s in all_syms}
        subs_map = {sym_by_name[k]: v for k, v in self.params_dict.items() if k in sym_by_name}

        s_th1 = sym_by_name["theta1"]
        s_th2 = sym_by_name["theta2"]
        s_th3 = sym_by_name["theta3"]
        s_px = sym_by_name["px"]
        s_py = sym_by_name["py"]
        s_pz = sym_by_name["pz"]

        self._fk_fn = sp.lambdify((s_th1, s_th2, s_th3), list(sp.N(p_foot.subs(subs_map))), modules="numpy")
        self._jv_fn = sp.lambdify((s_th1, s_th2, s_th3), sp.N(J_v.subs(subs_map)), modules="numpy")
        self._pts_fn = sp.lambdify((s_th1, s_th2, s_th3), sp.N(pts_expr.subs(subs_map)), modules="numpy")
        self._rots_fn = sp.lambdify((s_th1, s_th2, s_th3), sp.N(rots_expr.subs(subs_map)), modules="numpy")
        self._th1_fn = sp.lambdify((s_px, s_py, s_pz), sp.N(th1_expr.subs(subs_map)), modules="numpy")
        self._D_fn = sp.lambdify((s_px, s_py, s_pz, s_th1), sp.N(D_expr.subs(subs_map)), modules="numpy")
        self._E_fn = sp.lambdify((s_px, s_py, s_pz, s_th1), sp.N(E_expr.subs(subs_map)), modules="numpy")
        self._th2_fn = sp.lambdify((D_sym, E_sym, K_sym, S_sym), sp.N(th2_expr.subs(subs_map)), modules="numpy")

    def fk(self, q):
        """輸入 q=[th1, th2, th3]，回傳足端在 {b} 的位置 [x, y, z]"""
        vals = self._fk_fn(float(q[0]), float(q[1]), float(q[2]))
        return np.array([float(v) for v in vals], dtype=float)

    def ik(self, p_target, th1_ref=0.0, th3_sign=-1.0):
        """輸入目標位置 p_target=[x, y, z]，回傳關節角 [th1, th2, th3]"""
        x, y, z = float(p_target[0]), float(p_target[1]), float(p_target[2])

        q1_base = float(np.asarray(self._th1_fn(x, y, z), dtype=float).item())
        cand_q1 = [wrap_to_pi(q1_base), wrap_to_pi(q1_base + np.pi)]
        q1 = min(cand_q1, key=lambda c: abs(wrap_to_pi(c - th1_ref)))

        d_val = float(np.asarray(self._D_fn(x, y, z, q1), dtype=float).item())
        e_val = float(np.asarray(self._E_fn(x, y, z, q1), dtype=float).item())
        l2_v = float(self.params_dict["L2"])
        l3_v = float(self.params_dict["L3"])

        c3 = float(np.clip((d_val**2 + e_val**2 - l2_v**2 - l3_v**2) / (2.0 * l2_v * l3_v), -1.0, 1.0))
        s3 = float(th3_sign) * np.sqrt(max(0.0, 1.0 - c3**2))
        q3 = float(np.arctan2(s3, c3))

        k_val = l2_v + l3_v * c3
        s_val = l3_v * s3
        q2 = float(np.asarray(self._th2_fn(d_val, e_val, k_val, s_val), dtype=float).item())

        return np.array([q1, q2, q3], dtype=float)

    def jacobian_v(self, q):
        """輸入 q=[th1, th2, th3]，回傳 3x3 位置雅可比矩陣 J_v"""
        return np.asarray(self._jv_fn(float(q[0]), float(q[1]), float(q[2])), dtype=float)

    def torque_from_foot_force(self, q, f_foot):
        """輸入 q 與足端力 f_foot（在 {b} 座標系下），回傳 tau = J_v^T * f_foot"""
        jv = self.jacobian_v(q)
        f_vec = np.asarray(f_foot, dtype=float).reshape(3)
        return jv.T @ f_vec

    def skeleton_points(self, q):
        """回傳 3x5 節點座標矩陣 [p_b, p_1, p_2, p_3, p_foot]（在 {b} 座標系下）"""
        return np.asarray(self._pts_fn(float(q[0]), float(q[1]), float(q[2])), dtype=float)

    def check_joint_limits(self, q):
        """檢查關節角是否皆在 joint_bounds 範圍內"""
        q_arr = np.asarray(q, dtype=float)
        return all(lo <= val <= hi for val, (lo, hi) in zip(q_arr, self.joint_bounds))
    
    def frame_rotations(self, q):
        """Return list of 3x3 rotation matrices [R_bb, R_b1, R_b2, R_b3, R_b4] in {b}"""
        arr = np.asarray(self._rots_fn(float(q[0]), float(q[1]), float(q[2])), dtype=float)
        return [arr[:, 3 * i : 3 * (i + 1)] for i in range(5)]

# %%
# 單腿運動學測試
leg_params = {"b": 0.12, "h": 0.04, "w": 0.05, "L1": 0.06, "L2": 0.22, "L3": 0.22} # 單腿機構參數
leg = SingleLegKinematics(leg_params) # 建立單腿運動學物件

q_orig = np.array([0.05, -0.45, -1.10]) # 原始關節角度
p_target = leg.fk(q_orig) # 計算正運動學得到的目標位置
q_sol = leg.ik(p_target, th1_ref=q_orig[0], th3_sign=np.sign(np.sin(q_orig[2])) or -1.0) # 計算逆運動學得到的關節角度解
p_check = leg.fk(q_sol) # 再次計算正運動學得到的檢查位置

print("往返位置誤差：", f"{np.linalg.norm(p_check - p_target):.3e} m")
print("關節角度誤差：", f"{np.linalg.norm(wrap_to_pi(q_sol - q_orig)):.3e} rad")



# %%
# %% plot 3D skeleton with local MD-H frames
leg_params = {"b": 0.25, "h": 0.06, "w": 0.12, "L1": 0.06, "L2": 0.22, "L3": 0.22}
leg = SingleLegKinematics(leg_params)

b, w, h = leg_params["b"], leg_params["w"], leg_params["h"]
q_orig = np.array([0.05, -1, 2.0])
pts_orig = leg.skeleton_points(q_orig)
R_list = leg.frame_rotations(q_orig)
node_labels = ["{b}", "{1}", "{2}", "{3}", "Foot"]

box_x0, box_x1 = -b, b
box_y0, box_y1 = -w, w
box_z0, box_z1 = -h, 0.0
vertices = np.array([
    [box_x0, box_y0, box_z0], [box_x1, box_y0, box_z0], [box_x1, box_y1, box_z0], [box_x0, box_y1, box_z0],
    [box_x0, box_y0, box_z1], [box_x1, box_y0, box_z1], [box_x1, box_y1, box_z1], [box_x0, box_y1, box_z1],
])
faces = [
    [vertices[0], vertices[1], vertices[5], vertices[4]],
    [vertices[2], vertices[3], vertices[7], vertices[6]],
    [vertices[0], vertices[3], vertices[7], vertices[4]],
    [vertices[1], vertices[2], vertices[6], vertices[5]],
    [vertices[4], vertices[5], vertices[6], vertices[7]],
    [vertices[0], vertices[1], vertices[2], vertices[3]],
]
edges = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

def draw_frame_arrows(ax, origin, R, length=0.055, lw=1.8, ratio=0.22, show_axis_text=True):
    o = np.asarray(origin, dtype=float).reshape(3)
    R_mat = np.asarray(R, dtype=float)
    axis_colors = ["#d62728", "#2ca02c", "#1f77b4"]  # local x: 紅, local y: 綠, local z: 藍
    axis_names = ["x", "y", "z"]
    for i in range(3):
        vec = R_mat[:, i] * length
        ax.quiver(o[0], o[1], o[2], vec[0], vec[1], vec[2],
                  color=axis_colors[i], arrow_length_ratio=ratio, linewidth=lw)
        if show_axis_text:
            tip = o + vec * 1.15
            ax.text(tip[0], tip[1], tip[2], axis_names[i], color=axis_colors[i], fontsize=7.5, fontweight="bold")

fig = plt.figure(figsize=(11, 8.5))
ax = fig.add_subplot(111, projection="3d")

poly = Poly3DCollection(faces, facecolors="#d9e2ec", edgecolors="#1f2933", linewidths=1.2, alpha=0.25)
ax.add_collection3d(poly)
for i, j in edges:
    ax.plot([vertices[i, 0], vertices[j, 0]],
            [vertices[i, 1], vertices[j, 1]],
            [vertices[i, 2], vertices[j, 2]], color="#1f2933", linewidth=1.3)

ax.scatter([0], [0], [0], color="black", s=45)
ax.text(0.01, 0.01, 0.012, "$O_b$ (0.000, 0.000, 0.000)", fontsize=9.5, fontweight="bold")

ax.plot([box_x0, box_x1], [box_y0, box_y0], [box_z1 + 0.025, box_z1 + 0.025], color="#b45309", linewidth=1.8)
ax.text(0.0, box_y0 - 0.02, box_z1 + 0.04, "$2b$", color="#b45309", fontsize=10, ha="center", fontweight="bold")

ax.plot([box_x1 + 0.03, box_x1 + 0.03], [box_y0, box_y1], [box_z1, box_z1], color="#0f766e", linewidth=1.8)
ax.text(box_x1 + 0.05, 0.0, box_z1 + 0.01, "$2w$", color="#0f766e", fontsize=10, va="center", fontweight="bold")

ax.plot([box_x1 + 0.03, box_x1 + 0.03], [box_y0 - 0.02, box_y0 - 0.02], [box_z0, box_z1], color="#7c3aed", linewidth=1.8)
ax.text(box_x1 + 0.05, box_y0 - 0.02, -h / 2.0, "$h$", color="#7c3aed", fontsize=10, va="center", fontweight="bold")

ax.plot(pts_orig[0], pts_orig[1], pts_orig[2], "o-", color="#e11d48", linewidth=2.5, markersize=6, label="Single Leg (q_orig)")

for idx, name in enumerate(node_labels):
    pt = pts_orig[:, idx]
    rot = R_list[idx]
    draw_frame_arrows(ax, pt, R=rot, length=0.055, lw=1.8, ratio=0.22, show_axis_text=True)
    ax.text(pt[0] + 0.006, pt[1] + 0.006, pt[2] + 0.006,
            f" {name} ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})", fontsize=8, color="#e11d48")

all_pts = np.hstack([vertices.T, pts_orig])
mid = all_pts.mean(axis=1)
half_span = max(np.ptp(all_pts[0]), np.ptp(all_pts[1]), np.ptp(all_pts[2]), 0.2) * 0.6
ax.set_xlim(mid[0] - half_span, mid[0] + half_span)
ax.set_ylim(mid[1] - half_span, mid[1] + half_span)
ax.set_zlim(mid[2] - half_span, mid[2] + half_span)
ax.set_box_aspect([1, 1, 1])

ax.set_xlabel("X in {b} (m)")
ax.set_ylabel("Y in {b} (m)")
ax.set_zlabel("Z in {b} (m)")
ax.set_title("Body Box + Single Leg Local MD-H Frames")
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig("local_mdh_frames_3d.png", dpi=150)
print("Saved local_mdh_frames_3d.png")

# %%
# %%
# 補齊符號變數與 MD-H 轉換矩陣（避免被前面浮點數覆蓋）
b_s, h_s, w_s, L1_s, L2_s, L3_s = sp.symbols("b h w L1 L2 L3", positive=True)
th1_s, th2_s, th3_s = sp.symbols("theta1 theta2 theta3", real=True)

Tb0_mdh = mdh_transform(b_s,   0,            -h_s, sp.rad(90))
T01_mdh = mdh_transform(-w_s,  -sp.rad(90), 0,    th1_s + sp.rad(90))
T12_mdh = mdh_transform(L1_s,  -sp.rad(90), 0,    th2_s)
T23_mdh = mdh_transform(L2_s,  0,            0,    th3_s)
T34_mdh = mdh_transform(L3_s,  0,            0,    0)

# 1. 連桿段距不變數檢查（應與 theta1, theta2, theta3 無關）
T_chain = [
    sp.eye(4),
    Tb0_mdh,
    sp.simplify(Tb0_mdh * T01_mdh),
    sp.simplify(Tb0_mdh * T01_mdh * T12_mdh),
    sp.simplify(Tb0_mdh * T01_mdh * T12_mdh * T23_mdh),
    sp.simplify(Tb0_mdh * T01_mdh * T12_mdh * T23_mdh * T34_mdh),
]
expected_dist2 = [
    b_s**2 + h_s**2,
    w_s**2,
    L1_s**2,
    L2_s**2,
    L3_s**2,
]
names = ["b->0", "0->1", "1->2", "2->3", "3->4"]

print("=== 1. 相鄰原點距離平方檢查 ===")
for name, T_prev, T_curr, exp2 in zip(names, T_chain[:-1], T_chain[1:], expected_dist2):
    d_vec = sp.simplify(T_curr[:3, 3] - T_prev[:3, 3])
    actual2 = sp.simplify(d_vec.dot(d_vec))
    diff2 = sp.simplify(actual2 - exp2)
    print(f"{name:5s} | 實際 - 預期 = {diff2}")

# 2. 雅可比矩陣 J_v vs 中心差分數值驗證
q_test = np.array([0.08, -0.50, -1.15], dtype=float)
J_ana = leg.jacobian_v(q_test)
J_num = np.zeros((3, 3), dtype=float)
eps = 1e-7
for j in range(3):
    dq = np.zeros(3, dtype=float)
    dq[j] = eps
    J_num[:, j] = (leg.fk(q_test + dq) - leg.fk(q_test - dq)) / (2.0 * eps)

print("\n=== 2. 雅可比矩陣 J_v 數值差分誤差 ===")
print("最大元素誤差：", f"{np.max(np.abs(J_ana - J_num)):.3e}")

# 3. 批次 FK -> IK -> FK 往返誤差測試
rng = np.random.default_rng(42)
q_samples = np.column_stack([
    rng.uniform(-0.4, 0.4, size=20),
    rng.uniform(-1.6, 0.2, size=20),
    rng.uniform(-2.2, -0.4, size=20),
])
pos_errs = []
for q_s in q_samples:
    p_t = leg.fk(q_s)
    th3_sgn = -1.0 if np.sin(q_s[2]) < 0 else 1.0
    q_r = leg.ik(p_t, th1_ref=q_s[0], th3_sign=th3_sgn)
    p_c = leg.fk(q_r)
    pos_errs.append(np.linalg.norm(p_c - p_t))

print("\n=== 3. 20 組隨機姿態 FK -> IK -> FK 往返位置誤差 ===")
print("最大位置誤差：", f"{np.max(pos_errs):.3e} m | 平均位置誤差：{np.mean(pos_errs):.3e} m")


