"""
Potential ET (PET) estimators, actual ET methods (Budyko and min-max) and the
long-term water balance Q = A (P - E).

The PET formulas are vectorised ports of the ones in the course module
HydrologicModelingCourse/get_usgs_gauge_data.py, kept identical so the app
reproduces the notebook numbers.

All PET functions take a daily DataFrame with the columns produced by
hydro_data.fetch_nasa_power (tmax, tmin, rh, wind, rs, ps, precip) and return
a Series in mm/day.
"""

import numpy as np
import pandas as pd

ALBEDO = 0.23  # reference crop
DAYS_PER_YEAR = 365.25
# km2 * mm/yr -> m3/s :  1e6 m2 * 1e-3 m / (365.25 * 86400 s)
KM2_MM_PER_YR_TO_CMS = 1.0 / (DAYS_PER_YEAR * 86.4)

PET_METHODS = {
    "penman": "Penman-Monteith (FAO-56)",
    "hargreaves": "Hargreaves-Samani",
    "blaney": "Blaney-Criddle",
    "priestley": "Priestley-Taylor",
    "turc": "Turc",
}

AET_METHODS = {
    "budyko": "Budyko curve",
    "minmax": "Min-max: E = min(PET, P) each day",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def saturation_vapor_pressure(t):
    """Saturation vapour pressure es (kPa) from temperature (degC)."""
    return 0.6108 * np.exp((17.27 * t) / (t + 237.3))


def delta_svp(t):
    """Slope of the saturation vapour pressure curve (kPa/degC)."""
    return 4098 * saturation_vapor_pressure(t) / (t + 237.3) ** 2


def psychrometric_constant(pressure_kpa):
    """Psychrometric constant gamma (kPa/degC)."""
    return 0.000665 * pressure_kpa


def net_radiation(rs, albedo=ALBEDO):
    """Net shortwave radiation (MJ/m2/day), used as Rn in the course code."""
    return (1 - albedo) * rs


def _tmean(met):
    return (met["tmax"] + met["tmin"]) / 2


# ---------------------------------------------------------------------------
# Potential ET (mm/day)
# ---------------------------------------------------------------------------

def pet_penman(met):
    """FAO-56 Penman-Monteith reference ET."""
    t = _tmean(met)
    delta = delta_svp(t)
    gamma = psychrometric_constant(met["ps"])
    es = (saturation_vapor_pressure(met["tmax"]) + saturation_vapor_pressure(met["tmin"])) / 2
    ea = es * met["rh"] / 100
    rn = net_radiation(met["rs"])
    u2 = met["wind"]
    num = 0.408 * delta * rn + gamma * (900 / (t + 273)) * u2 * (es - ea)
    den = delta + gamma * (1 + 0.34 * u2)
    return num / den


def pet_hargreaves(met):
    """Hargreaves-Samani reference ET."""
    t = _tmean(met)
    dt = (met["tmax"] - met["tmin"]).clip(lower=0)
    return 0.0023 * (t + 17.8) * np.sqrt(dt) * met["rs"]


def pet_blaney(met):
    """Blaney-Criddle reference ET (daylight hours from a sine approximation)."""
    t = _tmean(met)
    doy = met.index.dayofyear.to_numpy()
    daylight = 12 + 4 * np.sin(2 * np.pi * (doy - 80) / 365)
    return 0.0173 * daylight * (0.46 * t + 8)


def pet_priestley(met, alpha_pt=1.26, latent_heat=2.45):
    """Priestley-Taylor reference ET (soil heat flux G = 0 at daily scale)."""
    t = _tmean(met)
    delta = delta_svp(t)
    gamma = psychrometric_constant(met["ps"])
    rn = net_radiation(met["rs"])
    et = alpha_pt * delta * rn / (delta + gamma) / latent_heat
    return et.clip(lower=0)


def pet_turc(met):
    """Turc reference ET, with the humidity correction for RH < 50 %."""
    t = _tmean(met)
    rs_cal = met["rs"] * 23.9  # MJ/m2/day -> cal/cm2/day
    et = 0.013 * t / (t + 15) * (rs_cal + 50)
    et = et.where(met["rh"] >= 50, et * (1 + (50 - met["rh"]) / 70))
    return et.where(t > 0, 0.0)


_PET_FUNCS = {
    "penman": pet_penman,
    "hargreaves": pet_hargreaves,
    "blaney": pet_blaney,
    "priestley": pet_priestley,
    "turc": pet_turc,
}


def compute_pet(met, method):
    """Daily PET (mm/day) for one method key of PET_METHODS."""
    return _PET_FUNCS[method](met).rename(method)


def compute_all_pet(met):
    """DataFrame with one daily PET column (mm/day) per method."""
    return pd.DataFrame({m: compute_pet(met, m) for m in PET_METHODS})


# ---------------------------------------------------------------------------
# Actual ET
# ---------------------------------------------------------------------------

def budyko_ratio(aridity):
    """
    Budyko (1974) curve: E/P as a function of the aridity index phi = PET/P,
        E/P = sqrt( phi * tanh(1/phi) * (1 - exp(-phi)) )
    """
    phi = np.asarray(aridity, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(phi * np.tanh(1 / phi) * (1 - np.exp(-phi)))


def minmax_daily(pet, precip):
    """Min-max method: on each day ET is the smaller of demand (PET) and supply (P)."""
    return np.minimum(pet, precip)


# ---------------------------------------------------------------------------
# Long-term water balance
# ---------------------------------------------------------------------------

def long_term_balance(precip, pet, flow_cms, area_km2, aet_method):
    """
    Long-term balance Q = A (P - E) over days where every input is valid.

    Parameters
        precip, pet (Series): daily P and PET in mm/day
        flow_cms (Series): daily observed streamflow in m3/s
        area_km2 (float): drainage area
        aet_method (str): 'budyko' or 'minmax'

    Returns dict with mean annual P, PET, E, observed runoff depth (all mm/yr),
    modelled and observed mean flow (m3/s), and the relative error (%).
    """
    df = pd.DataFrame({"P": precip, "PET": pet, "Q": flow_cms}).dropna()
    if df.empty:
        raise ValueError("No days with streamflow, precipitation and PET all available.")

    p = df["P"].mean() * DAYS_PER_YEAR
    pet_y = df["PET"].mean() * DAYS_PER_YEAR
    if aet_method == "budyko":
        e = p * float(budyko_ratio(pet_y / p))
    elif aet_method == "minmax":
        e = minmax_daily(df["PET"], df["P"]).mean() * DAYS_PER_YEAR
    else:
        raise ValueError(f"Unknown actual ET method: {aet_method}")

    q_obs = df["Q"].mean()
    q_mod = area_km2 * (p - e) * KM2_MM_PER_YR_TO_CMS
    q_obs_mm = q_obs / (area_km2 * KM2_MM_PER_YR_TO_CMS)

    return {
        "P": p,
        "PET": pet_y,
        "E": e,
        "P_minus_E": p - e,
        "Q_obs_mm": q_obs_mm,
        "Q_obs": q_obs,
        "Q_mod": q_mod,
        "error_pct": 100 * (q_mod - q_obs) / q_obs if q_obs else np.nan,
        "aridity": pet_y / p,
        "evap_ratio_obs": 1 - q_obs_mm / p,
        "evap_ratio_mod": e / p,
        "n_days": len(df),
    }
