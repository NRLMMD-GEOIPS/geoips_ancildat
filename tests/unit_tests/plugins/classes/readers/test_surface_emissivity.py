# # # This source code is subject to the license referenced at
# # # https://github.com/NRLMMD-GEOIPS.

"""pytest test-suite for the surface_emissivity reader.

The reader picks one file per channel from the sensor, channel and month, then
reads each like the other readers. These tests need no data files. The
comparison with the Fortran is in the integration tests.
"""

import logging
from datetime import datetime

import pytest
import xarray as xr

from geoips_ancildat.plugins.classes.readers.surface_emissivity import (
    SurfaceEmissivityReaderPlugin,
)

# Main dataset as a workflow passes it: an ABI scan from July.
ABI_JULY = xr.Dataset(
    attrs={"source_name": "abi", "start_datetime": datetime(2021, 7, 15, 13, 45)}
)


# 1. File names. The AHI, ABI and CLAVRX-ABI files hold the same values, so only
#    this test catches a file read from the wrong sensor folder.
@pytest.mark.parametrize(
    "sensor, channel, month, relative_path",
    [
        ("ahi", "B13", 7, "emiss/AHI/MEAN_07_EMISS_HIMAWARI-8_AHI_103.DAT"),
        ("ABI", "b11", 1, "emiss/ABI/MEAN_01_EMISS_GOESR_ABI_085.DAT"),
        (
            "Clavrx-Abi",
            "B15",
            12,
            "emiss/CLAVRX-ABI/MEAN_12_EMISS_GOESR_CLAVRX-ABI_123.DAT",
        ),
        ("seviri", "B09", 7, "emiss/SEVIRI/MEAN_07_EMISS_MSG_SEVIRI_108.DAT"),
    ],
    ids=["ahi", "abi", "clavrx-abi", "seviri"],
)
def test_file_name(sensor, channel, month, relative_path):
    """The file name comes from the sensor, channel and month, in any case."""
    reader = SurfaceEmissivityReaderPlugin()
    assert reader.get_relative_path(reader.get_sensor(sensor), channel, month) == (
        relative_path
    )


# 2. Inputs the reader cannot use.
def test_unknown_sensor_raises():
    """A sensor with no emissivity files raises, even one debra supports."""
    with pytest.raises(ValueError, match="does not support sensor VIIRS"):
        SurfaceEmissivityReaderPlugin().get_sensor("viirs")


def test_unknown_channel_raises():
    """A channel missing from the sensor's table raises."""
    with pytest.raises(ValueError, match="does not support ABI channel B01"):
        SurfaceEmissivityReaderPlugin().get_relative_path("ABI", "B01", 7)


def test_bad_month_raises():
    """A month outside 1 to 12 raises."""
    with pytest.raises(ValueError, match="from 1 to 12"):
        SurfaceEmissivityReaderPlugin().get_month(13)


def test_no_channels_raises():
    """A call with no channels raises before anything else."""
    with pytest.raises(ValueError, match="needs chans"):
        SurfaceEmissivityReaderPlugin().call(fnames=None, xarray_obj=ABI_JULY)


# 3. Where the sensor and month come from.
def test_sensor_and_month_from_xarray_obj():
    """With no arguments, the xarray_obj source_name and start month are used."""
    reader = SurfaceEmissivityReaderPlugin()
    assert reader.get_sensor(xarray_obj=ABI_JULY) == "ABI"
    assert reader.get_month(xarray_obj=ABI_JULY) == 7


def test_arguments_win_over_xarray_obj(caplog):
    """The arguments are used, and each difference is logged."""
    reader = SurfaceEmissivityReaderPlugin()
    with caplog.at_level(logging.INFO):
        assert reader.get_sensor("seviri", ABI_JULY) == "SEVIRI"
        # YAML reads `month: 08` as the string "08".
        assert reader.get_month("08", ABI_JULY) == 8
    assert "instead of the xarray_obj source_name" in caplog.text
    assert "instead of the xarray_obj start_datetime month" in caplog.text


def test_no_sensor_or_month_raises():
    """With no input for the sensor or month, the reader raises."""
    reader = SurfaceEmissivityReaderPlugin()
    with pytest.raises(ValueError, match="needs sensor"):
        reader.get_sensor(xarray_obj=xr.Dataset())
    with pytest.raises(ValueError, match="needs month"):
        reader.get_month(xarray_obj=xr.Dataset())


# 4. METADATA lists every channel's file without reading any data.
def test_metadata_lists_every_file():
    """METADATA names the file of each channel."""
    result = SurfaceEmissivityReaderPlugin().call(
        fnames=None, metadata_only=True, chans=["B11", "B13"], xarray_obj=ABI_JULY
    )
    assert list(result) == ["METADATA"]
    assert result["METADATA"].attrs["source_file_names"] == [
        "MEAN_07_EMISS_GOESR_ABI_085.DAT",
        "MEAN_07_EMISS_GOESR_ABI_103.DAT",
    ]
