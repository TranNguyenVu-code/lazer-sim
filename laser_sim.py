"""
Mô phỏng nhiệt độ trong da khi triệt lông bằng laser
====================================================
Mô hình 2D trục đối xứng (r, z): một sợi lông nằm trên trục r = 0, xuyên qua thượng bì
và trung bì, kết thúc bằng hành lông hình cầu ở độ sâu z_b.

Bước 1 – Ánh sáng: mật độ năng lượng trong da phi(z) giảm dần theo độ sâu.
Bước 2 – Sinh nhiệt: nơi có chất hấp thụ (melanin, máu) nhận nhiệt Q = mu_a * phi / tau_p.
Bước 3 – Truyền nhiệt: giải phương trình truyền nhiệt bằng sai phân hữu hạn (thể tích hữu hạn).
Bước 4 – Đánh giá: so nhiệt độ hành lông (mục tiêu) với thượng bì (cần bảo vệ),
         tìm "cửa sổ an toàn" [F_min, F_max] của mật độ năng lượng.

Nguồn thông số:
  [J98]  Jacques S.L. (1998) Skin optics, omlc.org/news/jan98/skinoptics.html
         - hấp thụ của melanin, nền da; tỉ lệ melanosome theo màu da; thượng bì 60 µm
  [SN04] Svaasand L.O., Nelson J.S. (2004) J Biomed Opt 9(2):353-361
         - hấp thụ của máu (80% oxy), hấp thụ khác, tán xạ, g = 0,85; melanin hành lông 35 cm^-1 (694 nm)
         - hành lông đường kính 300 µm; hệ số khuếch tán nhiệt 1,2e-7 m2/s; dẫn nhiệt 0,4 W/(m.K)
         - nhiệt độ da ban đầu 35 °C; ngưỡng tổn thương: thượng bì 60-65 °C, nang lông 65 °C
         - mật độ năng lượng ngay dưới bề mặt gấp 2-3 lần năng lượng chiếu (do tán xạ ngược);
           bằng năng lượng chiếu ở độ sâu ~2 mm (694-800 nm) và ~3 mm (1064 nm)
"""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import math

# Hàm lỗi erf cho mảng numpy, dùng math.erf của Python (không cần cài scipy).
erf = np.vectorize(math.erf, otypes=[float])

# ----------------------------------------------------------------------------
# 1. Số liệu quang học
# ----------------------------------------------------------------------------
LASERS = {"Ruby 694 nm": 694, "Alexandrite 755 nm": 755, "Diode 800 nm": 800, "Nd:YAG 1064 nm": 1064}
BLOOD_SN04 = {694: 3.16, 755: 3.96, 800: 4.19, 1064: 3.04}      # cm^-1, máu 80% oxy [SN04]
# Dải nước được lấy từ bảng Hale–Querry (1973), kèm trong data/.
_HERE = Path(__file__).resolve().parent
_WATER_FILE = "water_absorption_hale_querry.csv"


def _find_water_csv():
    """Tìm file CSV trong data/ (cấu trúc chuẩn) hoặc ngay cạnh laser_sim.py."""
    for cand in (_HERE / "data" / _WATER_FILE, _HERE / _WATER_FILE):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Không tìm thấy '{_WATER_FILE}'. Hãy đặt file vào thư mục "
        f"'{_HERE / 'data'}' (cùng cấp với laser_sim.py).")


def load_water_table(path=None):
    """Đọc bảng Hale–Querry: trả về (bước sóng nm, mu_a cm^-1), sắp xếp theo bước sóng.
    Đọc theo vị trí cột (không theo tên) và bỏ BOM, để file lưu lại bằng Excel vẫn đọc được."""
    data = np.loadtxt(path or _find_water_csv(), delimiter=",", skiprows=1,
                      usecols=(0, 1), encoding="utf-8-sig", ndmin=2)
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, 1]


WATER_DATA_PATH = _find_water_csv()
_WATER_LAMBDA, _WATER_MUA = load_water_table(WATER_DATA_PATH)

def water_mua(lam):
    """Hệ số hấp thụ của nước (cm^-1), nội suy từ bộ dữ liệu Hale–Querry."""
    return float(np.interp(float(lam), _WATER_LAMBDA, _WATER_MUA))

# Tổng hấp thụ nền không phải máu/melanin theo SN04. Tách phần nước từ
# bảng Hale–Querry và giữ phần dư theo từng bước sóng để tránh đếm hai lần.
OTHER_TOTAL_SN04 = {694: 0.25, 755: 0.25, 800: 0.25, 1064: 0.35}
OTHER_RESIDUAL = {lam: total - water_mua(lam) for lam, total in OTHER_TOTAL_SN04.items()}

def mua_other(lam):
    return OTHER_RESIDUAL[lam] + water_mua(lam)
F_BLOOD = 0.02           # tỉ lệ thể tích máu trong trung bì [SN04]
MU_DERM_MEL_694 = 0.5    # cm^-1, melanin trung bình của các nang lông trong trung bì [SN04]
MU_HAIR_694 = 35.0       # cm^-1, melanin hành lông ở 694 nm [SN04]
G_ANISO = 0.85           # hệ số dị hướng [SN04]
MUS_577 = 250.0          # cm^-1, hệ số tán xạ ở 577 nm [SN04]
K_BACK = 2.5             # tán xạ ngược: phi ngay dưới bề mặt = 2-3 lần năng lượng chiếu [SN04]

SKIN_TONES = {           # tỉ lệ thể tích melanosome trong thượng bì: điểm giữa khoảng [J98]
    "Da sáng (f_mel 1,3–6,3%)": 0.038,
    "Da trung bình (f_mel 11–16%)": 0.135,
    "Da sẫm (f_mel 18–43%)": 0.305,
}
HAIR_COLORS = {          # hệ số nhân melanin của lông (giả định của mô hình)
    "Lông đen / nâu sẫm": 1.0,
    "Lông nâu": 0.5,
    "Lông sáng màu": 0.2,
}


def mua_mel(lam):
    """Hấp thụ của melanin trong melanosome, cm^-1 [J98]."""
    return 6.6e11 * np.power(lam, -3.33)


def mel_shape(lam):
    """Phổ tương đối của melanin, = 1 tại 694 nm."""
    return mua_mel(lam) / mua_mel(694.0)


def mua_base(lam):
    return 0.244 + 85.3 * np.exp(-(lam - 154.0) / 66.2)


def mua_epi(lam, f_mel):
    return f_mel * mua_mel(lam) + (1.0 - f_mel) * mua_base(lam)


def mua_dermis_light(lam):
    """Hấp thụ của trung bì dùng cho suy giảm ánh sáng (máu + nền + melanin nang lông)."""
    return F_BLOOD * BLOOD_SN04[lam] + mua_other(lam) + MU_DERM_MEL_694 * mel_shape(lam)


def mua_dermis_heat(lam):
    """Hấp thụ của trung bì tại chỗ dùng để sinh nhiệt (không tính melanin, vì nang lông đã vẽ riêng)."""
    return F_BLOOD * BLOOD_SN04[lam] + mua_other(lam)


def mus_reduced(lam):
    return MUS_577 * (577.0 / lam) * (1.0 - G_ANISO)


def mu_eff(lam):
    """Hệ số suy giảm hiệu dụng theo lý thuyết khuếch tán: sqrt(3 mu_a (mu_a + mu_s'))."""
    ma = mua_dermis_light(lam)
    return np.sqrt(3.0 * ma * (ma + mus_reduced(lam)))


def calibrate_c(k_back=K_BACK):
    """Hiệu chỉnh 1 hệ số c sao cho phi(2 mm) = năng lượng chiếu ở 800 nm,
    với thượng bì kiểu [SN04]: mu_a(694) = 10 cm^-1, dày 100 µm."""
    lam, d, z = 800, 0.010, 0.20
    t_epi = np.exp(-10.0 * mel_shape(lam) * d)
    return np.log(k_back * t_epi) / (mu_eff(lam) * (z - d))


C_CAL = float(calibrate_c())


def depth_where_phi_equals_F0(lam, c=C_CAL, k_back=K_BACK):
    """Độ sâu (mm) tại đó phi = năng lượng chiếu, với thượng bì kiểu [SN04]. Dùng để kiểm chứng."""
    d = 0.010
    t_epi = np.exp(-10.0 * mel_shape(lam) * d)
    return 10.0 * (d + np.log(k_back * t_epi) / (c * mu_eff(lam)))


# ----------------------------------------------------------------------------
# 2. Thông số mô phỏng
# ----------------------------------------------------------------------------
@dataclass
class Params:
    lam: int = 800                 # bước sóng, nm (694, 755, 800, 1064)
    f_mel: float = 0.135           # tỉ lệ melanosome trong thượng bì
    hair_factor: float = 1.0       # màu lông (1 = đen)
    tau_ms: float = 30.0           # độ rộng xung, ms
    cooling: bool = True           # làm mát tiếp xúc bề mặt
    t_cool: float = 5.0            # nhiệt độ đầu làm lạnh, °C
    t_pre: float = 0.5             # thời gian làm lạnh trước xung, s
    d_epi_um: float = 60.0         # bề dày thượng bì, µm [J98]
    r_hair_um: float = 40.0        # bán kính thân lông, µm (giả định: lông đường kính 80 µm)
    r_bulb_um: float = 150.0       # bán kính hành lông, µm [SN04: đường kính 300 µm]
    z_bulb_mm: float = 3.0         # độ sâu tâm hành lông, mm (giả định)
    R_mm: float = 0.5              # bán kính miền tính (nửa khoảng cách giữa hai sợi lông)
    Z_mm: float = 4.0              # chiều sâu miền tính
    h_um: float = 10.0             # bước lưới
    k_back: float = K_BACK
    c_cal: float = C_CAL
    kappa: float = 1.2e-3          # cm^2/s [SN04]
    rho_c: float = 3.33            # J/(cm^3.K) = 0,4 W/(m.K) / 1,2e-7 m^2/s [SN04]
    T0: float = 35.0               # °C [SN04]
    T_epi_limit: float = 60.0      # °C, ngưỡng tổn thương thượng bì [SN04]
    T_target: float = 65.0         # °C, ngưỡng tổn thương nang lông [SN04]
    r_epi_check_mm: float = 0.3    # chỉ xét thượng bì giữa các nang lông (r >= 0,3 mm)
    t_after_ms: float = 20.0       # tính thêm sau khi tắt xung
    F_track: float = None          # nếu đặt: ghi chính xác nhiệt độ cao nhất của thượng bì theo thời gian với F này


@dataclass
class Result:
    p: Params
    r: np.ndarray
    z: np.ndarray
    times: np.ndarray
    phi_unit: np.ndarray           # phi(z)/F0
    base_end: np.ndarray           # nhiệt độ khi không chiếu laser, ở cuối xung
    unit_end: np.ndarray           # tăng nhiệt trên 1 J/cm^2, ở cuối xung
    base_peak: np.ndarray          # tại thời điểm hành lông nóng nhất
    unit_peak: np.ndarray
    bulb_base_t: np.ndarray        # nhiệt độ mép hành lông theo thời gian (không laser)
    bulb_unit_t: np.ndarray        # ... trên 1 J/cm^2
    F_min: float                   # năng lượng nhỏ nhất để mép hành lông đạt T_target
    F_max: float                   # năng lượng lớn nhất để thượng bì chưa vượt T_epi_limit
    epi_base_t: np.ndarray = field(default=None)
    epi_unit_t: np.ndarray = field(default=None)
    energy_check: float = np.nan   # sai số bảo toàn năng lượng (chỉ khi không làm mát)
    masks: dict = field(default_factory=dict)

    @property
    def window(self):
        return self.F_max / self.F_min

    def temperature_end(self, F):
        return self.base_end + F * self.unit_end

    def temperature_peak(self, F):
        return self.base_peak + F * self.unit_peak

    def bulb_curve(self, F):
        """Nhiệt độ mép hành lông theo thời gian với năng lượng F."""
        return self.bulb_base_t + F * self.bulb_unit_t

    def epi_curve(self, F=None):
        """Nhiệt độ cao nhất của thượng bì (giữa các nang lông) theo thời gian.
        Chính xác khi mô phỏng chạy với F_track = F; nếu không, là ước tính theo ô nóng nhất."""
        if self.p.F_track is not None:
            return self.epi_base_t.copy()
        return self.epi_base_t + F * self.epi_unit_t


def phi_profile(z_cm, p: Params, mu_a_epi):
    d = p.d_epi_um * 1e-4
    mu_att = p.c_cal * mu_eff(p.lam)
    phi = np.where(z_cm < d, p.k_back * np.exp(-mu_a_epi * z_cm),
                   p.k_back * np.exp(-mu_a_epi * d) * np.exp(-mu_att * (z_cm - d)))
    return phi


def simulate(p: Params) -> Result:
    h = p.h_um * 1e-4
    nr = int(round(p.R_mm * 0.1 / h))
    nz = int(round(p.Z_mm * 0.1 / h))
    r = (np.arange(nr) + 0.5) * h
    z = (np.arange(nz) + 0.5) * h
    RR, ZZ = np.meshgrid(r, z)

    # --- bản đồ hệ số hấp thụ dùng để sinh nhiệt ---
    lam = p.lam
    mu_e = mua_epi(lam, p.f_mel)
    mu_hair = MU_HAIR_694 * mel_shape(lam) * p.hair_factor
    d = p.d_epi_um * 1e-4
    zb, rb, rh = p.z_bulb_mm * 0.1, p.r_bulb_um * 1e-4, p.r_hair_um * 1e-4
    epi = ZZ < d
    shaft = (RR < rh) & (ZZ < zb)
    bulb = (RR ** 2 + (ZZ - zb) ** 2) < rb ** 2
    hair = shaft | bulb
    mu_map = np.where(epi, mu_e, mua_dermis_heat(lam))
    mu_map = np.where(hair, mu_hair, mu_map)

    phi = phi_profile(z, p, mu_e)                       # phi(z)/F0
    tau = p.tau_ms * 1e-3
    S_unit = (mu_map * phi[:, None]) / (tau * p.rho_c)   # K/s cho F0 = 1 J/cm^2

    # mép hành lông: ô hành lông có ít nhất một ô láng giềng không thuộc hành lông
    inner = bulb.copy()
    inner[1:-1, 1:-1] = bulb[1:-1, 1:-1] & bulb[:-2, 1:-1] & bulb[2:, 1:-1] & bulb[1:-1, :-2] & bulb[1:-1, 2:]
    bulb_edge = bulb & ~inner
    epi_check = epi & (RR >= p.r_epi_check_mm * 0.1)

    # --- hệ số sai phân (thể tích hữu hạn, tọa độ trụ) ---
    face_r = np.arange(1, nr) * h
    inv_r = 1.0 / (r * h * h)
    kap = p.kappa
    dt = h * h / (5.5 * kap)
    t_end = tau + p.t_after_ms * 1e-3
    nsteps = int(np.ceil(t_end / dt))
    dt = t_end / nsteps
    n_pulse = int(round(tau / dt))

    def lap(T, T_top, T_bot):
        fr = (T[:, 1:] - T[:, :-1]) * face_r
        L = np.zeros_like(T)
        L[:, :-1] += fr
        L[:, 1:] -= fr
        L *= inv_r
        fz = T[1:, :] - T[:-1, :]
        Lz = np.zeros_like(T)
        Lz[:-1, :] += fz
        Lz[1:, :] -= fz
        if T_top is not None:
            Lz[0, :] += 2.0 * (T_top - T[0, :])
        Lz[-1, :] += 2.0 * (T_bot - T[-1, :])
        return L + Lz / (h * h)

    # --- điều kiện ban đầu ---
    if p.cooling:
        Tb = p.t_cool + (p.T0 - p.t_cool) * erf(ZZ / (2.0 * np.sqrt(kap * p.t_pre)))
        top_b, top_u = p.t_cool, 0.0
    else:
        Tb = np.full((nz, nr), p.T0)
        top_b, top_u = None, None
    U = np.zeros((nz, nr))

    times = np.arange(1, nsteps + 1) * dt
    bulb_b_t = np.empty(nsteps)
    bulb_u_t = np.empty(nsteps)
    epi_b_t = np.empty(nsteps)        # nhiệt độ thượng bì (giữa nang lông) theo thời gian
    epi_u_t = np.empty(nsteps)
    Fmax = np.inf
    absorbed = 0.0
    peak_val, base_peak, unit_peak = -np.inf, None, None
    base_end = unit_end = None
    vol = (2 * np.pi * r * h * h)[None, :] * np.ones((nz, 1))   # thể tích ô (cm^3)

    for n in range(nsteps):
        src = S_unit if n < n_pulse else 0.0
        Tb = Tb + dt * kap * lap(Tb, top_b, p.T0)
        U = U + dt * (kap * lap(U, top_u, 0.0) + src)
        if n < n_pulse:
            absorbed += float(np.sum(S_unit * vol)) * dt * p.rho_c
        bb = float(np.mean(Tb[bulb_edge]))
        bu = float(np.mean(U[bulb_edge]))
        bulb_b_t[n], bulb_u_t[n] = bb, bu
        e_u = U[epi_check]
        e_b = Tb[epi_check]
        pos = e_u > 1e-12
        if np.any(pos):
            Fmax = min(Fmax, float(np.min((p.T_epi_limit - e_b[pos]) / e_u[pos])))
        if p.F_track is not None:
            epi_b_t[n], epi_u_t[n] = float(np.max(e_b + p.F_track * e_u)), 0.0
        else:
            k_idx = int(np.argmax(e_u))
            epi_b_t[n], epi_u_t[n] = float(e_b[k_idx]), float(e_u[k_idx])
        if n == n_pulse - 1:
            base_end, unit_end = Tb.copy(), U.copy()
        if bu > peak_val:
            peak_val, base_peak, unit_peak = bu, Tb.copy(), U.copy()

    F_min = float(np.min((p.T_target - bulb_b_t) / np.maximum(bulb_u_t, 1e-12)))
    F_min = max(F_min, 0.0)
    energy_err = np.nan
    if not p.cooling:
        stored = float(np.sum(U * vol)) * p.rho_c
        # nhiệt mất qua đáy miền tính là rất nhỏ trong vài chục ms
        energy_err = (stored - absorbed) / absorbed

    return Result(p=p, r=r, z=z, times=times, phi_unit=phi, base_end=base_end, unit_end=unit_end,
                  base_peak=base_peak, unit_peak=unit_peak, bulb_base_t=bulb_b_t, bulb_unit_t=bulb_u_t,
                  F_min=F_min, F_max=float(Fmax), epi_base_t=epi_b_t, epi_unit_t=epi_u_t,
                  energy_check=energy_err,
                  masks={"epi": epi, "hair": hair, "bulb": bulb, "bulb_edge": bulb_edge, "epi_check": epi_check})


def verdict(res: Result, F: float):
    """Đánh giá một mức năng lượng F (J/cm^2)."""
    if res.F_max <= res.F_min:
        return "none", "Không có cửa sổ an toàn: muốn hành lông đủ nóng thì thượng bì sẽ bị bỏng."
    if F < res.F_min:
        return "low", f"Chưa đủ năng lượng: cần ít nhất khoảng {res.F_min:.0f} J/cm²."
    if F > res.F_max:
        return "burn", f"Nguy cơ bỏng thượng bì: nên giữ dưới khoảng {res.F_max:.0f} J/cm²."
    return "ok", f"Trong cửa sổ an toàn ({res.F_min:.0f}–{res.F_max:.0f} J/cm²)."



# ----------------------------------------------------------------------------
# Bảng nguồn dữ liệu (hiển thị trong công cụ và báo cáo)
# ----------------------------------------------------------------------------
REF_J98 = ("Jacques S.L. (1998). Skin optics. Oregon Medical Laser Center News",
           "https://omlc.org/news/jan98/skinoptics.html")
REF_SN04 = ("Svaasand L.O., Nelson J.S. (2004). On the physics of laser-induced selective photothermolysis "
            "of hair follicles. Journal of Biomedical Optics 9(2): 353–361",
            "https://doi.org/10.1117/1.1646174")
REF_HQ73 = ("Hale G.M., Querry M.R. (1973). Optical constants of water in the 200-nm to 200-µm wavelength region. "
            "Applied Optics 12(3): 555–563",
            "https://doi.org/10.1364/AO.12.000555")
REF_OMLC = ("Oregon Medical Laser Center (OMLC). Bảng hệ số hấp thụ của nước theo Hale & Querry (1973), "
            "tệp hale73.txt (λ tính bằng nm, μa tính bằng cm⁻¹) – nguồn trực tiếp của file "
            "data/water_absorption_hale_querry.csv",
            "https://omlc.org/spectra/water/data/hale73.txt")
DATA_SOURCES = [
    ("Bảng hấp thụ của nước (file data/water_absorption_hale_querry.csv)",
     "Chép nguyên từ tệp hale73.txt của OMLC, đổi sang CSV; nội suy tuyến tính tại bước sóng laser", "HQ73, OMLC"),
    # (đại lượng, giá trị dùng trong mô hình, nguồn)
    ("Hấp thụ của melanin (trong melanosome)", "6,6×10¹¹·λ^−3,33 cm⁻¹", "J98"),
    ("Hấp thụ nền của da (không melanin, không máu)", "0,244 + 85,3·exp[−(λ−154)/66,2] cm⁻¹", "J98"),
    ("Tỉ lệ melanosome trong thượng bì f_mel", "da sáng 1,3–6,3%; trung bình 11–16%; sẫm 18–43% (dùng điểm giữa)", "J98"),
    ("Bề dày thượng bì", "60 µm", "J98"),
    ("Hấp thụ của máu (80% oxy)", "3,16 / 3,96 / 4,19 / 3,04 cm⁻¹ tại 694 / 755 / 800 / 1064 nm", "SN04"),
    ("Tỉ lệ máu trong trung bì", "2%", "SN04"),
    ("Hấp thụ nền khác của trung bì (tổng theo SN04)", "0,25 cm⁻¹ (694–800 nm); 0,35 cm⁻¹ (1064 nm), tách phần nước từ dataset", "SN04"),
    ("Hấp thụ nước trong dataset tại các bước sóng laser", " / ".join(f"{water_mua(lam):.4f}".replace(".", ",") for lam in LASERS.values()) + " cm⁻¹ (694 / 755 / 800 / 1064 nm)", "HQ73, OMLC"),
    ("Melanin trung bình của nang lông trong trung bì", "0,5 cm⁻¹ tại 694 nm", "SN04"),
    ("Hấp thụ của melanin hành lông", "35 cm⁻¹ tại 694 nm", "SN04"),
    ("Tán xạ và hệ số dị hướng", "μs = 250·(577/λ) cm⁻¹; g = 0,85", "SN04"),
    ("Tán xạ ngược ngay dưới bề mặt", "2–3 lần năng lượng chiếu (dùng 2,5)", "SN04"),
    ("Độ sâu mà φ = năng lượng chiếu (dùng để hiệu chỉnh)", "≈ 2 mm (694–800 nm); ≈ 3 mm (1064 nm)", "SN04"),
    ("Đường kính hành lông", "300 µm", "SN04"),
    ("Hệ số khuếch tán nhiệt; độ dẫn nhiệt", "1,2×10⁻⁷ m²/s; 0,4 W/(m·K)", "SN04"),
    ("Nhiệt độ da ban đầu", "35 °C", "SN04"),
    ("Ngưỡng tổn thương thượng bì; nang lông", "60–65 °C (dùng 60); 65 °C", "SN04"),
    ("Thời gian làm lạnh trước xung", "0,5–1 s (dùng 0,5 s)", "SN04"),
    ("Bán kính thân lông", "40 µm", "Giả định (có thanh điều chỉnh)"),
    ("Độ sâu hành lông", "3 mm", "Giả định (có thanh điều chỉnh; xem phân tích độ nhạy)"),
    ("Nhiệt độ đầu làm lạnh", "5 °C", "Giả định (có thanh điều chỉnh)"),
    ("Hệ số màu lông nâu / sáng", "0,5 / 0,2 lần lông đen", "Giả định"),
]
REFS = {"J98": REF_J98, "SN04": REF_SN04, "HQ73": REF_HQ73, "OMLC": REF_OMLC}

if __name__ == "__main__":
    import time
    for lam in (694, 755, 800, 1064):
        print(lam, "c=%.3f" % C_CAL, "depth phi=F0: %.2f mm" % depth_where_phi_equals_F0(lam),
              "mu_eff=%.2f" % mu_eff(lam))
    t0 = time.time()
    res = simulate(Params(lam=800, f_mel=0.135, cooling=False))
    print("no cooling: Fmin %.1f Fmax %.1f W %.2f  energy err %.2e  (%.2fs)" %
          (res.F_min, res.F_max, res.window, res.energy_check, time.time() - t0))
    t0 = time.time()
    res = simulate(Params(lam=800, f_mel=0.135, cooling=True))
    print("cooling:    Fmin %.1f Fmax %.1f W %.2f  (%.2fs)" % (res.F_min, res.F_max, res.window, time.time() - t0))