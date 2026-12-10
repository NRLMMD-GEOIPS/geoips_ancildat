# # # This source code is subject to the license referenced at
# # # https://github.com/NRLMMD-GEOIPS.

"""pytest test-suite that runs each reader as a step of an order-based workflow.

This package ships no workflow plugin, so each test builds a small workflow
of two steps. A stand-in satellite reader gives the points of a Fortran
comparison case, as an ABI scan. The ancillary reader step reads at those
points, the way a real workflow uses these readers. Its output must equal
the Fortran output.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from geoips.config import config
from geoips.interfaces.class_based.readers import BaseReaderPlugin
from geoips.interfaces.class_based.workflow import Workflow
from geoips.pydantic_models.v1.workflows import WorkflowSpecModel

pytestmark = [pytest.mark.integration, pytest.mark.full]

# Time of the fine surface_temperature case, and in July like the emissivity case.
SATELLITE_START = datetime(2021, 7, 15, 13, 45)

# Reader name -> (comparison case, step arguments, output variable, data file
# inside the ancillary data folder).
WORKFLOW_CASES = {
    "city_lights_ancildat": (
        "city_lights",
        "fine",
        {},
        "city_lights",
        "city_lights/city_lights.bin",
    ),
    "land_sea_mask_ancildat": (
        "land_sea_mask",
        "fine",
        {},
        "land_sea_mask",
        "lw_mask/lw_geo_2001001_v03m.bin",
    ),
    "elevation_ancildat": (
        "elevation",
        "fine",
        {},
        "elevation",
        "elevation/elevation.bin",
    ),
    # An extra step argument, to check that GeoIPS accepts it. It equals the
    # satellite start time.
    "surface_temperature_ancildat": (
        "surface_temperature",
        "fine",
        {"start_datetime": "2021-07-15T13:45:00Z"},
        "surface_temperature",
        "merra/196_13_ts_MERRA.tdf_540_samples_361_lines.bin",
    ),
    # The sensor and month come from the satellite data.
    "surface_emissivity_ancildat": (
        "surface_emissivity",
        "fine_abi_B13_m07",
        {"variables": ["B13"]},
        "surface_emissivity_B13",
        "emiss/ABI/MEAN_07_EMISS_GOESR_ABI_103.DAT",
    ),
}


class StandInSatelliteReader(BaseReaderPlugin):
    """Stand-in for a satellite reader: returns the points set on it."""

    interface = "readers"
    family = "standard"
    name = "stand_in_satellite_reader"

    def call(self, fnames):
        """Return the points as an ABI scan that starts at `SATELLITE_START`."""
        metadata = xr.Dataset(
            attrs={"source_name": "abi", "start_datetime": SATELLITE_START}
        )
        return {"satellite": self.points, "METADATA": metadata}


@pytest.mark.parametrize("reader_name", WORKFLOW_CASES)
def test_reader_runs_in_workflow(reader_name, load_golden, require_file, monkeypatch):
    """The reader step reads at the satellite points and equals the Fortran."""
    dataset_name, case_name, arguments, variable_name, relative_path = WORKFLOW_CASES[
        reader_name
    ]
    require_file(Path(config.output_paths.ancildat) / relative_path, "data file")
    points, expected = load_golden(dataset_name, case_name)

    # Let the workflow find the stand-in. Real names are found as usual.
    stand_in = StandInSatelliteReader()
    stand_in.points = points
    resolve_plugin = Workflow._resolve_plugin

    def resolve(kind, name):
        """Return the stand-in for its name, else the registered plugin."""
        if name == stand_in.name:
            return stand_in
        return resolve_plugin(kind, name)

    monkeypatch.setattr(Workflow, "_resolve_plugin", staticmethod(resolve))

    spec = WorkflowSpecModel.model_validate(
        {
            "steps": {
                "satellite": {"kind": "reader", "name": stand_in.name},
                "ancillary": {
                    "kind": "reader",
                    "name": reader_name,
                    "depends_on": ["satellite"],
                    "arguments": arguments,
                },
            }
        },
        # The stand-in is not registered, so skip the plugin name check.
        context={"skip_plugin_name_validation": True},
    )
    tree = Workflow(spec, workflow_name="ancildat_test").call(
        filenames=["satellite_scan.nc"]
    )

    node = tree["ancillary"]
    output = node[dataset_name][variable_name]
    # The satellite start time reached the reader, and it read the right file.
    assert node.attrs["start_datetime"] == SATELLITE_START
    assert node.attrs["source_file_names"] == [Path(relative_path).name]
    assert output.dtype == expected.dtype
    np.testing.assert_array_equal(output.values, expected)
