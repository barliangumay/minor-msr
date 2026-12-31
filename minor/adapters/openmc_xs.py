"""Homogenised 8-group constants of R-Z regions from OpenMC, and the multigroup model made of them.

The constants are those that `minor.neutronics` solves: fast group first, units 1/m, `scatter`
from group to group, `removal` without in-group scattering. OpenMC is imported only where needed.
"""

import numpy as np

# eV, ascending: the CASMO-8 structure
EDGES = np.array([0.0, 0.058, 0.14, 0.28, 0.625, 4.0, 5530.0, 8.21e5, 2e7])
GROUPS = len(EDGES) - 1
FAMILIES = 6  # delayed neutron families of ENDF/B-VII.1


def tallies(r_edges, z_edges) -> list:
    """Tallies over the regions with edges in cm; `reduce` reads them."""
    import openmc

    mesh = openmc.MeshFilter(openmc.CylindricalMesh(r_grid=r_edges, z_grid=z_edges))
    energy = openmc.EnergyFilter(EDGES)
    families = openmc.DelayedGroupFilter(list(range(1, FAMILIES + 1)))
    made = []
    for name, filters, scores in (
        ("rates", [mesh, energy], ["flux", "total", "nu-fission", "kappa-fission", "scatter",
                                    "inverse-velocity"]),
        ("moments", [mesh, energy, openmc.LegendreFilter(1)], ["scatter"]),
        ("transfer", [mesh, energy, openmc.EnergyoutFilter(EDGES)], ["nu-scatter", "nu-fission"]),
        ("delayed", [mesh, energy, families], ["delayed-nu-fission"]),
        ("delayed_out", [openmc.EnergyoutFilter(EDGES), families], ["delayed-nu-fission"]),
    ):
        tally = openmc.Tally(name=name)
        tally.filters, tally.scores = filters, scores
        made.append(tally)
    return made


def reduce(result, shape) -> dict:
    """Constants from a statepoint with `tallies`; `shape` is (axial, radial, groups)."""

    def read(name, *extra):
        return result.get_tally(name=name).mean.reshape(*extra, -1)  # the radius runs fastest

    rates = read("rates", *shape)
    flux, total, produced, energy, scattered, slowness = (rates[..., i].copy() for i in range(6))
    delayed = read("delayed", *shape, FAMILIES)[..., 0].copy()
    delayed_born = read("delayed_out", shape[-1], FAMILIES)[..., 0]
    moments = read("moments", *shape, 2)[..., 0]
    transfer = read("transfer", *shape, shape[-1])
    scatter, born = transfer[..., 0].copy(), transfer[..., 1]
    # The matrix and the P1 moment are analog estimates, total and flux track-length ones. In
    # thin walls the two differ enough to give a negative removal, so the analog tallies only
    # give ratios, applied to the track-length scattering rate.
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(moments[..., 0] > 0, scattered / moments[..., 0], 0.0)
    scatter = scatter * ratio[..., None]
    first = moments[..., 1] * ratio
    # a corner that no neutron of a group reached: take the region inside it
    for k, j, g in zip(*np.nonzero(flux == 0), strict=True):
        if j == 0:
            raise ValueError(f"no flux in group {g} of the region on the axis, axial row {k}")
        for array in (flux, total, produced, energy, first, scatter, born, slowness, delayed):
            array[k, j, g] = array[k, j - 1, g]
    # fast group first
    flip = np.s_[..., ::-1]
    flux, total, produced, energy, first = (a[flip] for a in (flux, total, produced, energy, first))
    scatter, born = (a[..., ::-1, ::-1] for a in (scatter, born))
    slowness = slowness[flip]
    delayed, delayed_born = delayed[..., ::-1, :], delayed_born[::-1]
    spectrum = born.sum(axis=(0, 1, 2))

    def per_flux(rate):
        return np.moveaxis(rate / flux, -1, 0) * 100  # (G, nz, nr), 1/m

    with np.errstate(invalid="ignore", divide="ignore"):
        family = np.where(produced[..., None] > 0, delayed / produced[..., None], 0.0)
    return {
        "inverse_velocity": per_flux(slowness),  # s/m, from s/cm
        "beta": np.moveaxis(family, (-1, -2), (0, 1)),  # (family, G, nz, nr)
        "chi_delayed": (delayed_born / delayed_born.sum(axis=0)).T,  # (family, G)
        "diffusion": np.moveaxis(flux / (3 * (total - first)), -1, 0) / 100,  # m
        "removal": per_flux(total - np.einsum("...gg->...g", scatter)),
        "production": per_flux(produced),
        "kappa": per_flux(energy),  # eV/m per unit flux
        # (G from, G to, nz, nr), in-group scattering left out of the removal
        "scatter": np.moveaxis(scatter / flux[..., None], (-2, -1), (0, 1)) * 100,
        "chi": spectrum / spectrum.sum(),
    }


def cap_transport(table: dict):
    """`table` with the transport cross section nowhere below the removal, and how many were.

    Below it the in-group scattering after the correction would be negative. Where absorption
    takes almost every collision the measured mean cosine comes from a handful of scatterings.
    """
    transport = 1 / (3 * table["diffusion"])
    low = transport < table["removal"]
    capped = np.where(low, table["removal"], transport)
    return table | {"diffusion": 1 / (3 * capped)}, int(low.sum())


def multigroup(table: dict, k: int, j: int) -> dict:
    """Constants of the region in axial row `k`, radial column `j` for multigroup transport, 1/cm.

    Total is the transport cross section and scattering isotropic, with the in-group term set so
    that the removal stays that of diffusion.
    """
    total = 1 / (3 * table["diffusion"][:, k, j]) / 100
    scatter = table["scatter"][:, :, k, j] / 100
    np.fill_diagonal(scatter, total - table["removal"][:, k, j] / 100)
    if scatter.min() < -1e-9:  # rounding aside
        raise ValueError(f"negative scattering {scatter.min():.3g} 1/cm in region ({k}, {j})")
    scatter = scatter.clip(min=0)
    return {
        "total": total,
        "scatter": scatter,
        "absorption": total - scatter.sum(axis=1),
        "nu_fission": table["production"][:, k, j] / 100,
        "kappa_fission": table["kappa"][:, k, j] / 100,  # eV/cm
    }


def multigroup_model(table: dict, folder, particles: int, batches: int, inactive: int, seed=1):
    """OpenMC multigroup model of the regions of `table`; writes its library into `folder`."""
    import openmc

    r = table["r_edges"] * 100
    z = table["z_edges"] * 100
    groups = openmc.mgxs.EnergyGroups(EDGES)
    library = openmc.MGXSLibrary(groups)
    materials, cells = [], []
    cylinders = [openmc.ZCylinder(r=radius) for radius in r[1:]]
    cylinders[-1].boundary_type = "vacuum"
    planes = [openmc.ZPlane(height) for height in z]
    planes[0].boundary_type = planes[-1].boundary_type = "vacuum"
    for k in range(len(z) - 1):
        for j in range(len(r) - 1):
            name = f"region_{k}_{j}"
            made = multigroup(table, k, j)
            data = openmc.XSdata(name, groups)
            data.order = 0
            data.set_total(made["total"])
            data.set_absorption(made["absorption"])
            data.set_scatter_matrix(made["scatter"][:, :, None])
            if made["nu_fission"].sum() > 0:
                data.set_nu_fission(made["nu_fission"])
                data.set_chi(table["chi"] / table["chi"].sum())
                data.set_kappa_fission(made["kappa_fission"])
            library.add_xsdata(data)
            material = openmc.Material(name=name)
            material.set_density("macro", 1.0)
            material.add_macroscopic(name)
            materials.append(material)
            region = -cylinders[j] & +planes[k] & -planes[k + 1]
            if j:
                region &= +cylinders[j - 1]
            cells.append(openmc.Cell(fill=material, region=region))
    path = f"{folder}/mgxs.h5"
    library.export_to_hdf5(path)
    materials = openmc.Materials(materials)
    materials.cross_sections = path
    settings = openmc.Settings()
    settings.energy_mode = "multi-group"
    settings.particles, settings.batches, settings.inactive = particles, batches, inactive
    settings.seed = seed
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-r[-1] / 2, -r[-1] / 2, z[0] / 2), (r[-1] / 2, r[-1] / 2, z[-1] / 2)),
        constraints={"fissionable": True},
    )
    return openmc.Model(geometry=openmc.Geometry(cells), materials=materials, settings=settings)
