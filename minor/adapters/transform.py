"""TRANSFORM, a Modelica library for thermal hydraulic systems, beside the L1 plant.

`model` writes a plant of `minor.thermal.plant_1d` as a Modelica model made of TRANSFORM parts, and
`run` compiles it with OpenModelica in Docker, without network, and reads the result:

    text = model(thermal, kinetics, start, {"pump": "0"})
    curves = run(text, stop=900)

Geometry, salt data, listed loss coefficients, pump curve and kinetics data come from MINOR. Balance
equations, wall friction, heat transfer coefficients, kinetics and time integration are TRANSFORM's
and OpenModelica's. Loops that are alike are one loop with parallel copies.

validation/transform/fetch.py gets the libraries and builds the image.
"""

import csv
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from minor.components.network import GRAVITY
from minor.design.exchanger import LEAKAGE_HEAT
from minor.thermal.friction import pipe as pipe_friction
from minor.thermal.friction import tube_bank
from minor.thermal.heat_transfer import LAMINAR, TURBULENT, wall_resistance
from minor.thermal.plant_1d import WALL_HEAT_CAPACITY, PlantLoops

BASE = "openmodelica/openmodelica:v1.27.1-minimal"
IMAGE = "minor-transform:1.3.0"  # built by validation/transform/fetch.py
LIBRARIES = ("msl/ModelicaServices/package.mo", "msl/Complex.mo", "msl/Modelica/package.mo",
             "transform/TRANSFORM/package.mo")
PRESSURE = 2e5  # Pa above the salt in the expansion tank; a liquid hardly feels it
# times the tolerance: pressure waves smaller than this are not followed
NOMINAL = 1e6  # Pa
# design pressures of the pump per share of flow, to hold a prescribed flow: about the density times
# the speed of sound over the area of a pipe, so pressure waves end at the pump and do not return
STIFFNESS = 50
COMPRESSIBILITY = 2.89e-10  # 1/Pa, of the library's FLiBe
PIPE = "TRANSFORM.Fluid.Pipes.GenericPipe_MultiTransferSurface"
CLOSURES = "TRANSFORM.Fluid.ClosureRelations"
HEAT = f"{CLOSURES}.HeatTransfer.Models.DistributedPipe_1D_MultiTransferSurface"


def available() -> bool:
    """Whether the image is there and Docker runs."""
    try:
        return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0
    except OSError:
        return False


def _list(values) -> str:
    """A Modelica array."""
    values = np.asarray(values, dtype=float)
    if values.ndim > 1:
        return "{" + ", ".join(_list(v) for v in values) + "}"
    return "{" + ", ".join(f"{v:.10g}" for v in values) + "}"


def _medium(name: str, salt, reference: float, groups: int) -> str:
    """A liquid of the library with the data of `salt`; its density is linear, so nothing is lost."""
    for key, form in (("density", "linear"), ("viscosity", "arrhenius"), ("heat_capacity", "constant"),
                      ("conductivity", "constant")):
        if salt.correlations[key].form != form:
            raise ValueError(f"{salt.name}: {key} must be {form} for TRANSFORM")
    density, cp = salt.density(reference), salt.heat_capacity(reference)
    a, b = salt.correlations["viscosity"].coefficients
    traces = f"""
    extraPropertiesNames=TRANSFORM.Utilities.Strings.fillNumString({groups}, "group"),
    C_nominal=fill(1.0, {groups}),""" if groups else ""
    return f"""
  package {name}
    extends TRANSFORM.Media.Interfaces.Fluids.PartialLinearFluid({traces}
    mediumName="{name}", constantJacobian=false, reference_p=1e5, reference_T={reference:.10g},
    reference_d={density:.10g}, reference_h={cp * (reference - 273.15):.10g}, reference_s=0,
    beta_const={-salt.correlations["density"].coefficients[1] / density:.10g},
    kappa_const={COMPRESSIBILITY}, cp_const={cp:.10g}, MM_const=0.04, T_default={reference:.10g});
    redeclare function extends dynamicViscosity
    algorithm
      eta := {a:.10g}*exp({b:.10g}/state.T);
      annotation(Inline=true);
    end dynamicViscosity;
    redeclare function extends thermalConductivity
    algorithm
      lambda := {salt.conductivity(reference):.10g};
      annotation(Inline=true);
    end thermalConductivity;
  end {name};"""


PUMP = """
  model Lift "raises the pressure by dp, whatever the flow"
    replaceable package Medium = Modelica.Media.Interfaces.PartialMedium;
    TRANSFORM.Fluid.Interfaces.FluidPort_Flow port_a(redeclare package Medium = Medium);
    TRANSFORM.Fluid.Interfaces.FluidPort_State port_b(redeclare package Medium = Medium);
    input Real dp;
  equation
    port_b.p = port_a.p + dp;
    port_a.m_flow + port_b.m_flow = 0;
    port_a.h_outflow = inStream(port_b.h_outflow);
    port_b.h_outflow = inStream(port_a.h_outflow);
    port_a.Xi_outflow = inStream(port_b.Xi_outflow);
    port_b.Xi_outflow = inStream(port_a.Xi_outflow);
    port_a.C_outflow = inStream(port_b.C_outflow);
    port_b.C_outflow = inStream(port_a.C_outflow);
  end Lift;"""


def _ring(network) -> list[tuple[int, int]]:
    """Pipes along the flow from the pump on, one of each parallel set, with the number of copies."""
    pipes = network.pipes
    first = network.pumps[0]
    found, at = [], first
    while True:
        copies = [i for i, p in enumerate(pipes)
                  if (p.length, p.volume, p.rise, p.design_flow) == (
                      pipes[at].length, pipes[at].volume, pipes[at].rise, pipes[at].design_flow)
                  and re.sub("_[a-h]$", "", p.name) == re.sub("_[a-h]$", "", pipes[at].name)]
        found.append((at, len(copies)))
        following = [i for i, p in enumerate(pipes) if p.start == pipes[at].end]
        if not following:
            raise ValueError(f"nothing follows pipe {pipes[at].name}")
        at = following[0]
        if at == first:
            if sum(n for _, n in found) != len(pipes):
                raise ValueError("the pipes do not form one ring through the pump: some are left over")
            return found
        if at in (i for i, _ in found):
            raise ValueError("the pipes do not form one ring through the pump")


def _short(name: str) -> str:
    return re.sub("_[a-h]$", "", name)


class _Loop:
    """The text of one network: medium, pipes, pump, tank."""

    def __init__(self, network, medium, start, flows, speed, diameters, prescribed, constant_losses,
                 running):
        self.ring, self.medium, self.network = _ring(network), medium, network
        self.names = [_short(network.pipes[i].name) for i, _ in self.ring]
        self.lines, self.equations, self.friction = [], [], []
        self.heat = {n: [] for n in self.names}  # W per cell, terms
        self.traces, self.surface, self.carried = {}, {}, {}
        whole = max(network.design[i] * n for i, n in self.ring)
        self.whole, copies = whole, dict(self.ring)
        self.copies = {_short(network.pipes[i].name): n for i, n in self.ring}
        flow = float(flows[self.ring[0][0]] * copies[self.ring[0][0]])
        for order, (i, n) in enumerate(self.ring):
            pipe, name = network.pipes[i], self.names[order]
            # the library takes no pipe that rises more than its length; volume and height are kept
            length = max(pipe.length, abs(pipe.rise))
            area = pipe.volume / length
            size = diameters.get(name, math.sqrt(4 * area / math.pi))
            free = order == 0  # the lift of the pump sets a pressure, so a flow element follows it
            models = pipe.cells + (1 if free else 0)
            coefficients, drop = self._losses(pipe, area, constant_losses, flow / whole)
            loss = f"{{({' + '.join(coefficients) or '0'})/{models} for i in 1:{models}}}"
            self.friction.append((pipe, area, size, length, drop, models))
            cell = length * (1 + 1e-9) / pipe.cells
            self.surface[name] = None
            self.lines.append((name, f"""
  {PIPE} {name}(
    redeclare package Medium = {medium}, nParallel={n},
    redeclare model Geometry = {CLOSURES}.Geometry.Models.DistributedVolume_1D.GenericPipe(
      nV={pipe.cells}, dimensions=fill({size:.10g}, {pipe.cells}), crossAreas=fill({area:.10g}, {pipe.cells}),
      dlengths=fill({cell:.10g}, {pipe.cells}), dheights=fill({pipe.rise / pipe.cells:.10g}, {pipe.cells}),
      surfaceAreas=fill(SURFACE, {pipe.cells}, 1)),
    redeclare model FlowModel = {CLOSURES}.PressureLoss.Models.DistributedPipe_1D.SinglePhase_Developed_2Region_NumStable(
      Ks_ab={loss}, Ks_ba={loss},
      m_flows(each nominal={pipe.design_flow:.10g}), firstOrder_dps_K(y_start={name.upper()}_LOSS, y(each nominal={NOMINAL / 1e3:.10g}))),
    redeclare model InternalHeatGen = {CLOSURES}.InternalVolumeHeatGeneration.Models.DistributedVolume_1D.GenericHeatGeneration(
      Q_gens={{HEATS}}),TRACES HEATTRANSFER
    exposeState_a={"false" if free else "true"}, exposeState_b=false,
    energyDynamics=Dynamics.FixedInitial, momentumDynamics=MOMENTUM,
    mediums(p(each nominal={NOMINAL:.10g})), ps_start={name.upper()}_PRESSURE, Ts_start={_list(start[network.cells[pipe.name]])},
    m_flow_a_start={flow:.10g}STARTS);"""))
        pump = network.pipes[self.ring[0][0]].pump
        self.pump, self.speed = pump, speed
        self.start = float(start[network.cells[network.pipes[self.ring[-1][0]].name]][-1])
        self._balance(start, flow, None if prescribed else pump[0] * pump[1].head(
            1.0 if running else 0.0, flow / whole))
        volume = sum(p.volume for p in network.pipes)
        tank = f"{medium}_tank"
        self.parts = f"""
  TRANSFORM.Fluid.Volumes.ExpansionTank_1Port {tank}(redeclare package Medium = {medium},
    A={0.2 * volume:.10g}, p_start={PRESSURE:.10g}, level_start=1, p_surface={PRESSURE:.10g}, T_start={self.start:.10g},
    massDynamics=Dynamics.FixedInitial);"""
        lift = f"{medium}_pump"
        self.flow = f"{self.names[0]}.m_flows[1]*{self.ring[0][1]}"
        if prescribed:
            head = f"{pump[0]:.10g}*(({prescribed})^2 + {STIFFNESS}*(({prescribed}) - {medium}_share))"
        else:
            a, b, c = pump[1].shape
            head = (f"{pump[0]:.10g}*(({a:.10g})*{speed}^2 + ({b:.10g})*{speed}*{medium}_share"
                    f" + ({c:.10g})*{medium}_share*abs({medium}_share))")
        self.parts += f"""
  Lift {lift}(redeclare package Medium = {medium}, dp={head});"""
        self.parts += f"\n  Real {medium}_share = {self.flow}/{whole:.10g} \"flow over its design value\";"
        self.links = [f"connect({self.names[-1]}.port_b, {lift}.port_a);",
                      f"connect({self.names[-1]}.port_b, {tank}.port);",
                      f"connect({lift}.port_b, {self.names[0]}.port_a);"]
        self.links += [f"connect({x}.port_b, {y}.port_a);"
                       for x, y in zip(self.names, self.names[1:], strict=False)]

    def _losses(self, pipe, area, constant, share) -> tuple[list[str], float]:
        """Loss coefficients from the listed drops, and their sum at the start. Wall friction is
        left to the library."""
        density = self.network.cell_mass[0] / self.network.volumes[0]
        out, total = [], 0.0
        for drop, loss in pipe.losses:
            if loss.law == "pipe":
                continue
            value = 2 * drop * density * area**2 / pipe.design_flow**2
            k = f"{value:.10g}"
            if loss.law == "tube_bank" and not constant:
                design = tube_bank(loss.reynolds, loss.pitch_ratio)
                k += (f"*bank(max({loss.reynolds:.10g}*abs({self.medium}_share), 1), {loss.pitch_ratio:.10g})"
                      f"/{design:.10g}")
                value *= tube_bank(max(loss.reynolds * abs(share), 1), loss.pitch_ratio) / design
            out.append(k)
            total += value
        return out, total

    def _balance(self, temperatures, flow, lift):
        """Pressures at the start. What is left of the balance accelerates the salt evenly: a jump
        anywhere would ring round the loop at the speed of sound and set the time step."""
        salt, elements = self.network.salt, []
        for order, (pipe, area, size, length, k, models) in enumerate(self.friction):
            t = temperatures[self.network.cells[pipe.name]]
            density, one, n = salt.density(t), flow / self.copies[self.names[order]], pipe.cells
            shares = np.ones(models)  # of a cell, between the points where the pressure is known
            shares[-1] = 0.5
            if models > n:
                shares[0] = 0.5
            else:
                shares[0] += 0.5 if n > 1 else 0.0
            upstream = density[np.maximum(np.arange(models) - (models - n), 0)]
            speed = one / upstream / area
            reynolds = np.maximum(np.abs(one) * size / area / salt.viscosity(t.mean()), 1e-3)
            wall = pipe_friction(reynolds) * length / n * shares / size * upstream * speed * np.abs(speed) / 2
            minor = k / models * upstream * speed * np.abs(speed) / 2
            weight = upstream * GRAVITY * pipe.rise / n * shares
            elements.append((minor, minor + wall + weight, length / n * shares / area))
        inertia = sum(e[2].sum() for e in elements)
        needed = sum(e[1].sum() for e in elements)
        lift = needed if lift is None else lift  # a prescribed flow gets the pressure it takes
        left = lift - needed
        at = PRESSURE + lift + salt.density(temperatures.mean()) * GRAVITY
        for order, (minor, drop, inertance) in enumerate(elements):
            n = self.friction[order][0].cells
            ends = at - np.cumsum(drop + left * inertance / inertia)
            pressures = np.concatenate([[at], ends[:-1]])[-n:]
            at = ends[-1]
            name = self.names[order]
            text = self.lines[order][1]
            text = text.replace(f"{name.upper()}_LOSS", _list(minor))
            self.lines[order] = (name, text.replace(f"{name.upper()}_PRESSURE", _list(pressures)))

    def text(self, momentum: str) -> str:
        out = self.parts
        for name, line in self.lines:
            heats = " + ".join(self.heat[name]) or f"zeros({self.cells(name)})"
            traces = ""
            if name in self.traces:
                traces = f"""
    redeclare model InternalTraceGen = {CLOSURES}.InternalTraceGeneration.Models.DistributedVolume_Trace_1D.GenericTraceGeneration(
      mC_gens={self.traces[name]}),"""
            area, transfer = self.surface[name] or (1.0, "")
            out += (line.replace("{HEATS}", heats).replace("TRACES", traces).replace("MOMENTUM", momentum)
                    .replace("SURFACE", f"{area:.10g}").replace("HEATTRANSFER", transfer)
                    .replace("STARTS", self.carried.get(name, "")))
        return out

    def cells(self, name: str) -> int:
        return self.network.pipes[self.ring[self.names.index(name)][0]].cells

    def slice(self, name: str) -> slice:
        return self.network.cells[self.network.pipes[self.ring[self.names.index(name)][0]].name]


BANK = """
  function bank "friction of a bank of tubes, Taborek, as in minor.thermal.friction"
    input Real re;
    input Real ratio;
    output Real f;
  protected
    Real a;
    Real b;
  algorithm
    a := if re >= 1e4 then 0.372 elseif re >= 1e3 then 0.486 elseif re >= 1e2 then 4.570 elseif re >= 10 then 45.1 else 48.0;
    b := if re >= 1e4 then -0.123 elseif re >= 1e3 then -0.152 elseif re >= 1e2 then -0.476 elseif re >= 10 then -0.973 else -1.0;
    f := a*(1.33/ratio)^(7/(1 + 0.14*sqrt(re)))*re^b;
  end bank;"""


LAWS = f"""
  function nusselt_l1 "in a tube, as minor.thermal.heat_transfer.tube_nusselt"
    input Real re;
    input Real pr;
    output Real nu;
  protected
    Real r;
    Real e;
  algorithm
    r := max(re, {TURBULENT});
    e := (0.79*log(r) - 1.64)^(-2)/8;
    nu := e*(r - 1000)*pr/(1 + 12.7*sqrt(e)*(pr^(2/3) - 1));
    if re < {TURBULENT} then
      r := max(re - {LAMINAR}, 0)/{TURBULENT - LAMINAR};
      nu := (1 - r)*4.36 + r*nu;
    end if;
  end nusselt_l1;
  function colburn_l1 "across a bank, Taborek, as minor.thermal.heat_transfer.bank_colburn"
    input Real re;
    input Real ratio;
    output Real j;
  protected
    Real a;
    Real b;
  algorithm
    a := if re >= 1e3 then 0.321 elseif re >= 1e2 then 0.593 elseif re >= 10 then 1.360 else 1.400;
    b := if re >= 1e3 then -0.388 elseif re >= 1e2 then -0.477 elseif re >= 10 then -0.657 else -0.667;
    j := a*(1.33/ratio)^(1.450/(1 + 0.14*re^0.519))*re^b;
  end colburn_l1;"""


def _table(name, times, values) -> str:
    """A function through the points without kinks: each kink would send a pressure wave round the
    loop. Between two points it stays between their values."""
    slopes = PchipInterpolator(times, values).derivative()(times)
    return f"""
  function {name}
    input Real t;
    output Real y;
  protected
    constant Real x_[:] = {_list(times)};
    constant Real y_[:] = {_list(values)};
    constant Real d_[:] = {_list(slopes)};
    Integer i;
    Real h;
    Real s;
    Real at;
  algorithm
    at := min(max(t, x_[1]), x_[end]);
    i := 1;
    while i < size(x_, 1) - 1 and at > x_[i + 1] loop
      i := i + 1;
    end while;
    h := x_[i + 1] - x_[i];
    s := (at - x_[i])/h;
    y := y_[i]*(1 + 2*s)*(1 - s)^2 + d_[i]*h*s*(1 - s)^2 + y_[i + 1]*s^2*(3 - 2*s) - d_[i + 1]*h*s^2*(1 - s);
  end {name};"""


def model(thermal: PlantLoops, kinetics, start: dict, disturbances: dict | None = None, *,
          diameters: dict | None = None, settle: float = 2000.0, flow: str | None = None,
          inlet: str | None = None, hold_power: bool = False, decay=None, weights: str = "importance",
          constant_losses: bool = False, momentum: str = "FixedInitial", parameters: dict | None = None,
          tables: dict | None = None, laws: str = "library") -> str:
    """The plant as Modelica text. `start` is the state of `thermal` to begin from, with the `precursors` of
    the state of `kinetics` added.

    `disturbances` are Modelica expressions in `t`, seconds after the plant has settled for `settle`
    seconds with its power held: `pump` and `coolant_pump` (drive, 0 is off), `sink` (share of the
    heat sinks), `reactivity`. `flow` prescribes the share of the design flow and `inlet` the
    temperature (K) at which the salt leaves the exchanger, both as expressions in `t`. With
    `hold_power` the power never moves and `loss` gives the reactivity that takes. `decay` is a
    `DecayHeat`. `weights="none"` counts a neutron emitted in the core fully and elsewhere not, and
    puts all fissions in the core: the way the library's own reactor example does it.

    `parameters` (name: value) may be used in the expressions; `run` can change them without a new
    compilation, which takes minutes. `tables` (name: (times, values)) become functions of time: write
    `name(t)`. `laws="l1"` takes the heat transfer in and around the tubes from L1, to tell a difference
    of laws from one of the codes.
    """
    given = {"pump": "1", "coolant_pump": "1", "sink": "1", "reactivity": "0"} | (disturbances or {})
    unknown = set(given) - {"pump", "coolant_pump", "sink", "reactivity"}
    if unknown:
        raise ValueError(f"unknown disturbances: {sorted(unknown)}")
    if weights not in ("importance", "none"):
        raise ValueError(f"weights must be 'importance' or 'none', got {weights!r}")
    if laws not in ("library", "l1"):
        raise ValueError(f"laws must be 'library' or 'l1', got {laws!r}")
    core, fuel, coolant = thermal.core, thermal.fuel, thermal.coolant
    x, groups = start["temperature"], len(kinetics.fractions)
    guess = thermal.guess
    diameters = dict(diameters or {})
    for joint, *_ in thermal.joints:
        diameters[_short(joint.fuel if joint.fuel_in_tubes else joint.coolant)] = joint.exchanger.inner
    hot = _Loop(fuel, "Fuel", x[: fuel.size], fuel.flows(start["fuel_loops"]), "fuel_speed", diameters,
                flow, constant_losses, start["fuel_speeds"][0] > 0)
    loops = [hot]
    if coolant:
        cold = _Loop(coolant, "Coolant", x[thermal.at_coolant], coolant.flows(start["coolant_loops"]),
                     "coolant_speed", diameters, None, constant_losses, start["coolant_speeds"][0] > 0)
        loops.append(cold)
    fission = _short(core.pipe)
    parts, equations, functions = [], [], ""
    for name, value in (parameters or {}).items():
        parts.append(f"\n  parameter Real {name} = {value:.10g};")
    for name, (times, values) in (tables or {}).items():
        functions += _table(name, times, values)
    if "tube_bank" in fuel.loss_law and not constant_losses:
        functions += BANK
    if laws == "l1":
        functions += LAWS

    # neutrons: `weight` is what an emission counts, `births` where fissions are
    births, weight = kinetics.births, kinetics.importance
    if weights == "none":
        births, weight = np.zeros(fuel.size), np.zeros(fuel.size)
        births[thermal.core_cells], weight[thermal.core_cells] = thermal.flux, 1.0
    beta, count = kinetics.fractions.sum(), thermal.flux.size
    # neutrons per joule. It cancels in the kinetics; this value, and not the true 7.5e10, keeps the
    # precursors in a kilogram of salt near 1, where the absolute tolerance of the solver makes sense
    atoms = 1e5 / kinetics.power
    carried = start["precursors"] * kinetics.generation_time * atoms
    arriving = []
    for name in hot.names:
        cells, n = hot.slice(name), hot.copies[name]
        born = births[cells] * n
        parts.append(f"\n  parameter Real {name}_born[{born.size}] = {_list(born)};")
        hot.traces[name] = (f"{{{{{name}_born[i]*betas[j]*{atoms:.10g}*power - lambdas[j]*{name}.mCs[i, j]*{n}"
                            f" for j in 1:{groups}}} for i in 1:{hot.cells(name)}}}")
        hot.carried[name] = f",\n    Cs_start={_list(carried[:, cells].T)}"
        if weight[cells].any():
            arriving.append(f"{_list(weight[cells])}*{name}.mCs[:, j]*{n}")
    salt_part, graphite_part = kinetics.coefficients
    parts.append(f"""
  record Groups
    extends TRANSFORM.Nuclear.ReactorKinetics.Data.PrecursorGroups.PartialPrecursorGroup(
      extraPropertiesNames=TRANSFORM.Utilities.Strings.fillNumString({groups}, "group"),
      C_nominal=fill(1.0, {groups}), lambdas={_list(kinetics.decay)},
      alphas={_list(kinetics.fractions / beta)}, Beta={beta:.10g});
  end Groups;
  parameter Real betas[{groups}] = {_list(kinetics.fractions)};
  parameter Real lambdas[{groups}] = {_list(kinetics.decay)};
  Real counted[{groups}] = {{{" + ".join(arriving)} for j in 1:{groups}}};
  Real loss = {beta:.10g} - lambdas*counted/({atoms:.10g}*power) "delayed neutrons lost by the flow";
  Real salt = {_list(kinetics.weight)}*{fission}.mediums.T "weighted, for the feedback";
  Real graphite = {_list(kinetics.weight)}*moderator.T;
  Real power = neutrons.Q_fission;
  Real held(start=0, fixed=true) "reactivity of the rods that keeps the power while the plant settles";
  Real salt_0(start=0, fixed=true);
  Real graphite_0(start=0, fixed=true);
  TRANSFORM.Nuclear.ReactorKinetics.PointKinetics_L1_atomBased_external neutrons(
    redeclare record Data = Groups, nV=1, Q_nominal={kinetics.power:.10g}, nu_bar_start=2.4,
    w_f_start={2.4 / atoms:.10g}, Lambda_start={kinetics.generation_time:.10g}, Vs={{1}}, mCs={{counted}},
    SF_Q_fission={{1}}, specifyPower={str(hold_power).lower()}, energyDynamics=Dynamics.FixedInitial,
    Q_fission_input={kinetics.power:.10g},
    rho_input=held + (if t < 0 then 1e-3*error else {salt_part:.10g}*(salt - salt_0)
      + ({graphite_part:.10g})*(graphite - graphite_0) + ({given["reactivity"]})));
  Real error = 1 - power/{kinetics.power:.10g};""")
    equations.append("der(held) = if t < 0 then 1e-4*error else 0;")
    # the reference of the feedback follows until the plant is let go
    equations += [f"der({v}_0) = if t < 0 then ({v} - {v}_0)/1 else 0;" for v in ("salt", "graphite")]

    # heat: fission, decay, graphite, sinks
    if decay is not None:
        shares, rates = np.asarray(decay.fraction), np.asarray(decay.decay)
        parts.append(f"""
  parameter Real shares[{shares.size}] = {_list(shares)};
  parameter Real rates[{shares.size}] = {_list(rates)};
  Real stored[{shares.size}](start={_list(shares / rates)}, each fixed=true) "over the design power, s";
  Real afterheat = {kinetics.power:.10g}*rates*stored;""")
        equations.append(f"der(stored) = shares*power/{kinetics.power:.10g} - rates.*stored;")
        prompt = f"{1 - shares.sum():.10g}"
    else:
        parts.append("\n  Real afterheat = 0;")
        prompt = "1"
    volume = fuel.volumes.sum()
    for name in hot.names:
        cells, n = hot.slice(name), hot.copies[name]
        hot.heat[name].append(f"{_list(thermal.births[cells] * n)}*(({prompt}) - {core.graphite_fraction:.10g})*power")
        hot.heat[name].append(f"fill({fuel.volumes[cells][0] * n / volume:.10g}*afterheat, {hot.cells(name)})")
    parts.append(f"""
  Modelica.Thermal.HeatTransfer.Components.HeatCapacitor moderator[{count}](
    each C={core.graphite_capacity / count:.10g}, T(start={_list(x[thermal.at_graphite])}, each fixed=true));
  Modelica.Thermal.HeatTransfer.Components.ThermalConductor film[{count}](each G={core.conductance / count:.10g});
  Modelica.Thermal.HeatTransfer.Sources.PrescribedHeatFlow gammas[{count}](
    Q_flow={_list(thermal.flux * core.graphite_fraction)}*power);""")
    equations += ["connect(gammas.port, moderator.port);", "connect(moderator.port, film.port_a);",
                  f"connect(film.port_b, {fission}.heatPorts[:, 1]);"]
    hot.surface[fission] = (1.0, f"""
    use_HeatTransfer=true, redeclare model HeatTransfer = {HEAT}.Ideal,""")
    for loop, offset in zip(loops, (0, thermal.at_coolant.start), strict=False):
        for name in loop.names:
            cells, n = loop.slice(name), loop.copies[name]
            share = thermal.sink[offset + cells.start]
            if share and not (inlet and loop is hot):
                boundary = thermal.sink_heat[offset + cells.start] / share
                loop.heat[name].append(f"(-{share * n:.10g}*sink)*({name}.mediums.T .- {boundary:.10g})")
            elif share:
                seconds = 1.0  # in which the exchanger brings the salt to the measured temperature
                capacity = thermal.capacity[cells.start] / seconds
                loop.heat[name].append(f"{capacity:.10g}*(fill({inlet}, {loop.cells(name)}) - {name}.mediums.T)")
    parts.append(f"\n  Real sink = if t < 0 then 1 else {given['sink']};")

    # exchangers
    done = set()
    for joint, _, wall, _ in thermal.joints:
        name, other = _short(joint.fuel), _short(joint.coolant)
        if name in done:
            continue
        done.add(name)
        hx, n, cells = joint.exchanger, hot.copies[name], wall.size
        area = hx.area * hx.correction / cells * n
        solid = wall_resistance(hx.outer, hx.inner, hx.wall_conductivity) / 2
        metal = math.pi / 4 * (hx.outer**2 - hx.inner**2) * hx.length * hx.tubes * n * WALL_HEAT_CAPACITY
        sides = [(hot, name), (cold, other)]
        (inner, tubes), (outer, shell) = sides if joint.fuel_in_tubes else sides[::-1]
        salt, medium = outer.network.salt, outer.medium
        tube_law = f"{HEAT}.Nus_SinglePhase_2Region"
        if laws == "l1":
            tube_law = f"{HEAT}.Alphas(alphas0={{{{{tubes}_alpha[i]}} for i in 1:{cells}}})"
        inner.surface[tubes] = (math.pi * hx.inner * hx.length * hx.tubes * hx.correction / cells, f"""
    use_HeatTransfer=true, redeclare model HeatTransfer = {tube_law},""")
        outer.surface[shell] = (hx.area * hx.correction / cells, f"""
    use_HeatTransfer=true, redeclare model HeatTransfer = {HEAT}.Alphas(alphas0={{{{{shell}_alpha[i]}} for i in 1:{cells}}}),""")
        row = math.sqrt(3) / 2 * hx.pitch
        speed = f"max(abs({shell}.m_flows[i]), 1e-3)/{hx.cross_area:.10g}"
        gap = (hx.pitch - hx.outer) / hx.pitch  # Grimison starts from the speed before the bank
        across = f"""TRANSFORM.HeatAndMassTransfer.ClosureRelations.HeatTransfer.Functions.SinglePhase.ExternalFlow.Nu_Grimison_FlowAcrossTubeBanks(
      {gap:.10g}*{speed}*{hx.outer:.10g}/{shell}_eta[i],
      {shell}_eta[i]*{salt.heat_capacity(guess):.10g}/{medium}.thermalConductivity({shell}.mediums[i].state),
      {hx.outer:.10g}, {hx.pitch:.10g}, {row:.10g})"""
        if laws == "l1":
            reynolds = f"{speed}*{hx.outer:.10g}/{shell}_eta[i]"
            prandtl = (f"{shell}_eta[i]*{salt.heat_capacity(guess):.10g}"
                       f"/{medium}.thermalConductivity({shell}.mediums[i].state)")
            across = f"colburn_l1({reynolds}, {hx.pitch / hx.outer:.10g})*{reynolds}*({prandtl})^(1/3)"
            other_salt, other_medium = inner.network.salt, inner.medium
            flow_in = f"abs({tubes}.m_flows[i])/{hx.tubes * math.pi / 4 * hx.inner**2:.10g}"
            viscosity = f"{other_medium}.dynamicViscosity({tubes}.mediums[i].state)"
            conductivity = f"{other_medium}.thermalConductivity({tubes}.mediums[i].state)"
            parts.append(f"""
  Real {tubes}_alpha[{cells}] = {{{conductivity}/{hx.inner:.10g}*nusselt_l1(
      max({flow_in}*{hx.inner:.10g}/{viscosity}, 1),
      {viscosity}*{other_salt.heat_capacity(guess):.10g}/{conductivity}) for i in 1:{cells}}};""")
        parts.append(f"""
  Modelica.Thermal.HeatTransfer.Components.ThermalConductor {name}_inside[{cells}](each G={area / (solid + joint.fouling):.10g});
  Modelica.Thermal.HeatTransfer.Components.ThermalConductor {name}_outside[{cells}](each G={area / solid:.10g});
  Modelica.Thermal.HeatTransfer.Components.HeatCapacitor {name}_wall[{cells}](each C={metal / cells:.10g},
    T(start={_list(x[wall])}, each fixed=true));
  Real {shell}_eta[{cells}] = {medium}.dynamicViscosity({shell}.mediums.state);
  Real {shell}_alpha[{cells}] = {{{LEAKAGE_HEAT}*{medium}.thermalConductivity({shell}.mediums[i].state)/{hx.outer:.10g}
    *{across} for i in 1:{cells}}};""")
        # the walls count along the fuel, and the coolant comes the other way
        along = {name: "i", other: f"{cells + 1} - i"}
        equations += [f"connect({name}_inside.port_b, {name}_wall.port);",
                      f"connect({name}_wall.port, {name}_outside.port_a);",
                      f"for i in 1:{cells} loop connect({tubes}.heatPorts[{along[tubes]}, 1], {name}_inside[i].port_a); "
                      f"connect({name}_outside[i].port_b, {shell}.heatPorts[{along[shell]}, 1]); end for;"]

    # pumps: held by the motor, or running down
    for loop, drive in zip(loops, (given["pump"], given["coolant_pump"]), strict=False):
        if flow and loop is hot:
            continue
        pump, name = loop.pump[1], loop.speed
        first = 1.0 if start[f"{'fuel' if loop is hot else 'coolant'}_speeds"][0] > 0 else 0.0
        parts.append(f"\n  Real {name}(start={first}, fixed=true);")
        equations.append(
            f"der({name}) = if t > 0 and ({drive}) <= 0 then (if {name} > 0 then -({name}^2 + {pump.friction:.10g})"
            f"/{pump.coast_time:.10g} else 0) else 0;")

    media = _medium("Fuel", fuel.salt, guess, groups)
    if coolant:
        media += _medium("Coolant", coolant.salt, guess, 0)
    outputs = {
        "t": "t", "power": "power", "decay_power": "afterheat", "flow": f"{hot.flow}",
        "loss": "loss", "rods": "held",
        "core_inlet": f"{fission}.mediums[1].T", "core_outlet": f"{fission}.mediums[{count}].T",
        "hottest_fuel": "max({" + ", ".join(f"max({n}.mediums.T)" for n in hot.names) + "})",
        "coldest_fuel": "min({" + ", ".join(f"min({n}.mediums.T)" for n in hot.names) + "})",
        "hottest_graphite": "max(moderator.T)",
        "salt_reactivity": f"({salt_part:.10g})*(salt - salt_0)",
        "graphite_reactivity": f"({graphite_part:.10g})*(graphite - graphite_0)",
    }
    exchanger = _short(thermal.joints[0][0].fuel) if thermal.joints else next(
        n for n in hot.names if thermal.sink[hot.slice(n).start])
    before = hot.names[hot.names.index(exchanger) - 1]
    outputs["exchanger_inlet"] = f"{before}.mediums[{hot.cells(before)}].T"
    outputs["exchanger_outlet"] = f"{exchanger}.mediums[{hot.cells(exchanger)}].T"
    if coolant:
        outputs |= {
            "coolant_flow": cold.flow,
            "hottest_coolant": "max({" + ", ".join(f"max({n}.mediums.T)" for n in cold.names) + "})",
            "coldest_coolant": "min({" + ", ".join(f"min({n}.mediums.T)" for n in cold.names) + "})"}
    lines = "".join(f"\n  output Real o_{k} = noEvent({v});" for k, v in outputs.items())
    joined = "\n  ".join([e for loop in loops for e in (*loop.links, *loop.equations)] + equations)
    return f"""model Plant
  import Modelica.Fluid.Types.Dynamics;{media}{PUMP}{functions}
  inner TRANSFORM.Fluid.SystemTF systemTF;
  Real t = time - {settle:.10g} "after the plant is let go";{"".join(parts)}
{"".join(loop.text(f"Dynamics.{momentum}") for loop in loops)}{lines}
equation
  {joined}
end Plant;
"""


def run(text: str, stop: float, settle: float = 2000.0, step: float = 1.0, tolerance: float = 1e-5,
        longest: float = 20.0, solver: str = "ida",
        cases: dict[str, dict] | None = None, cpus: int = 2, memory: str = "3g", timeout: float = 1800.0, folder=None) -> dict:
    """Outputs of `text` from t = -`settle` to `stop`, every `step` seconds: arrays by name.

    `cases` (name: values of parameters of the model) gives a dict of such results; the model is
    compiled once. With `folder` (a path) the files are kept there. The integration stops at second
    order: higher orders follow every pressure wave in the salt, which costs a thousand times the steps.
    Its linear systems are solved dense: with the sparse solver of IDA, every second step failed to
    converge once a flow was prescribed (OpenModelica 1.27.1). `solver` can instead name an implicit
    Runge-Kutta method of OpenModelica's gbode. `sdirk2` is the one for hours of natural circulation:
    there IDA stays at steps of half a second, held by ripples of the flow as small as its tolerance.
    """
    if not available():
        raise RuntimeError(f"no Docker image {IMAGE}: run validation/transform/fetch.py")
    loads = "\n".join(f'loadFile("/modelica/{p}"); getErrorString();' for p in LIBRARIES)
    script = f"""{loads}
loadFile("Plant.mo"); getErrorString();
translateModel(Plant, stopTime={settle + stop:.10g}, numberOfIntervals={round((settle + stop) / step)}, tolerance={tolerance},
  method="ida", outputFormat="csv", variableFilter="o_.*"); getErrorString();
"""
    wanted = cases or {"result": {}}
    method = ("-idaLS=dense -maxIntegrationOrder=2" if solver == "ida" else f"-s=gbode -gbm={solver}")
    # compiled inside the container: thousands of small writes to a shared folder are slow
    commands = ["mkdir /tmp/plant && cp Plant.mo run.mos /tmp/plant && cd /tmp/plant",
                "omc run.mos > /work/omc.log 2>&1",
                # after omc has ended, as it keeps 1.5 GB that the compiler of C needs
                f"make -j{cpus} -f Plant.makefile >> /work/omc.log 2>&1", "test -x Plant || exit 3"]
    running = 0
    for name, values in wanted.items():
        if not re.fullmatch(r"\w+", name):
            raise ValueError(f"case names are letters, digits and _, got {name!r}")
        change = ",".join(f"{k}={v:.10g}" for k, v in values.items())
        commands.append(f"./Plant -noEventEmit {method} -maxStepSize={longest:.10g} -lv=LOG_STATS -r={name}.csv "
                        f"{'-override=' + change if change else ''} > {name}.log 2>&1 &")
        running += 1
        if running % max(cpus, 1) == 0:
            commands.append("wait")
    with tempfile.TemporaryDirectory() as temporary:
        where = Path(temporary).resolve()
        (where / "Plant.mo").write_text(text)
        (where / "run.mos").write_text(script)
        (where / "run.sh").write_text("\n".join([*commands, "wait"]) + "\n")
        subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--memory", memory, "--cpus", str(cpus),
             "-v", f"{where}:/work", "-w", "/work", IMAGE, "bash", "-c",
             f"timeout {int(timeout)} bash run.sh; cp /tmp/plant/*.csv /tmp/plant/*.log /work"],
            capture_output=True, text=True)
        if folder:
            shutil.copytree(where, folder, dirs_exist_ok=True)
        out = {}
        for name in wanted:
            log = where / f"{name}.log"
            told = log.read_text() if log.exists() else (where / "omc.log").read_text()
            if "The simulation finished successfully" not in told:
                errors = [line for line in told.splitlines()
                          if "rror" in line and "Curl" not in line and "index.json" not in line]
                raise RuntimeError(f"TRANSFORM did not finish {name}: " + "\n".join(errors[-15:])[-3000:])
            with (where / f"{name}.csv").open() as file:
                rows = list(csv.reader(file))
            values = np.array(rows[1:], dtype=float)
            out[name] = {k.removeprefix("o_"): values[:, i] for i, k in enumerate(rows[0]) if k.startswith("o_")}
    return out if cases else out["result"]
