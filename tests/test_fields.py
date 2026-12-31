import numpy as np
import pytest

from minor.core.fields import Field, Mesh

MESH = Mesh("core", np.array([1.0, 2.0]))


def test_field_has_registered_unit():
    assert Field("fuel_temperature", np.array([900.0, 910.0]), MESH).unit == "K"


def test_unknown_name_rejected():
    with pytest.raises(ValueError, match="fuel_temp"):
        Field("fuel_temp", np.array([900.0, 910.0]), MESH)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_rejected(bad):
    with pytest.raises(ValueError, match="fuel_temperature"):
        Field("fuel_temperature", np.array([900.0, bad]), MESH)


def test_shape_must_match_mesh():
    with pytest.raises(ValueError, match="shape"):
        Field("fuel_temperature", np.array([900.0]), MESH)


def test_values_are_copied_and_read_only():
    raw = np.array([900.0, 910.0])
    field = Field("fuel_temperature", raw, MESH)
    raw[0] = 0.0
    assert field.values[0] == 900.0
    with pytest.raises(ValueError):
        field.values[0] = 0.0


def test_negative_std_rejected():
    with pytest.raises(ValueError, match="std"):
        Field("reactivity", np.array([0.0, 0.0]), MESH, std=np.array([-1.0, 0.0]))


def test_mesh_volumes_must_be_positive():
    with pytest.raises(ValueError, match="volumes"):
        Mesh("core", np.array([1.0, 0.0]))
