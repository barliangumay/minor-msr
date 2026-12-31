"""Data of the CNRS benchmark, converted to SI."""

import tomllib
from dataclasses import dataclass
from importlib.resources import files

import numpy as np


@dataclass(frozen=True)
class Cnrs:
    length: float  # m, side of the square cavity
    density: float  # kg/m^3
    viscosity: float  # m^2/s
    heat_capacity: float  # J/m^3/K
    expansion: float  # 1/K
    prandtl: float
    schmidt: float
    reference_temperature: float  # K
    diffusion: np.ndarray  # m, per group
    total: np.ndarray  # 1/m
    fission: np.ndarray  # 1/m
    scatter: np.ndarray  # 1/m, [from group, to group]
    nu: np.ndarray
    chi_prompt: np.ndarray
    chi_delayed: np.ndarray
    energy_per_fission: float  # J
    inverse_velocity: np.ndarray  # s/m
    decay: np.ndarray  # 1/s, per precursor family
    beta: np.ndarray


def load_cnrs() -> Cnrs:
    path = files("minor.data") / "benchmarks" / "cnrs.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    array = {name: np.array(value) for name, value in data.items() if isinstance(value, list)}
    return Cnrs(
        length=data["length_m"],
        density=data["density_kg_m3"],
        viscosity=data["kinematic_viscosity_m2_s"],
        heat_capacity=data["volumetric_heat_capacity_J_m3_K"],
        expansion=data["thermal_expansion_1_K"],
        prandtl=data["prandtl"],
        schmidt=data["schmidt"],
        reference_temperature=data["reference_temperature_K"],
        diffusion=array["diffusion_cm"] * 1e-2,
        total=array["total_cm"] * 1e2,
        fission=array["fission_cm"] * 1e2,
        scatter=array["scatter_cm"] * 1e2,
        nu=array["nu"],
        chi_prompt=array["chi_prompt"],
        chi_delayed=array["chi_delayed"],
        energy_per_fission=data["energy_per_fission_J"],
        inverse_velocity=array["inverse_velocity_s_cm"] * 1e2,
        decay=array["decay_1_s"],
        beta=array["beta"],
    )
