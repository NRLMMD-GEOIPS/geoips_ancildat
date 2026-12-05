# # # This source code is subject to the license referenced at
# # # https://github.com/NRLMMD-GEOIPS.

"""Reader for the surface emissivity ancillary data files."""

import logging
from pathlib import Path

import numpy as np

from geoips_ancildat.plugins.classes.readers.utils.datetimes import to_utc_datetime
from geoips_ancildat.plugins.classes.readers.utils.flat_binary import (
    FlatBinaryReaderPlugin,
)
from geoips_ancildat.plugins.classes.readers.utils.indexing import fortran_grid_step

LOG = logging.getLogger(__name__)

# Satellite name used in the file names of each sensor.
SENSOR_SATELLITES = {
    "AHI": "HIMAWARI-8",
    "ABI": "GOESR",
    "CLAVRX-ABI": "GOESR",
    "SEVIRI": "MSG",
}

# Channel name -> code used in the file names: the channel's central
# wavelength in tenths of a micrometer. The data has no files for codes 006,
# 016, 062 and 134, so those channels raise FileNotFoundError when read.
AHI_CHANNEL_CODES = {
    "B03": "006",
    "B05": "016",
    "B07": "039",
    "B08": "062",
    "B11": "085",
    "B13": "103",
    "B14": "112",
    "B15": "123",
}
ABI_CHANNEL_CODES = {
    "B02": "006",
    "B05": "016",
    "B07": "039",
    "B08": "062",
    "B11": "085",
    "B13": "103",
    "B14": "112",
    "B15": "123",
}
SEVIRI_CHANNEL_CODES = {
    "B01": "006",
    "B03": "016",
    "B04": "039",
    "B05": "062",
    "B07": "087",
    "B09": "108",
    "B10": "120",
    "B11": "134",
}
CHANNEL_CODES = {
    "AHI": AHI_CHANNEL_CODES,
    "ABI": ABI_CHANNEL_CODES,
    "CLAVRX-ABI": ABI_CHANNEL_CODES,
    "SEVIRI": SEVIRI_CHANNEL_CODES,
}


class SurfaceEmissivityReaderPlugin(FlatBinaryReaderPlugin):
    """Read surface emissivity for satellite channels at the requested points.

    Values are ten-year mean surface emissivities, from 0 to 1, on a 0.05
    degree grid. There is one file for each sensor, channel and month. The
    files hold -9999 where there is no data, such as over water and near the
    poles.

    Each channel becomes its own variable, `surface_emissivity_<channel>`,
    with the channel name as given. Sensor and channel names can be in any
    case. The Fortran only accepted a sensor name in all upper or all lower
    case.
    """

    name = "surface_emissivity_ancildat"
    source_names = [name]
    # Filled in with the sensor, month, satellite and channel code.
    relative_path = (
        "emiss/{sensor}/MEAN_{month:02d}_EMISS_{satellite}_{sensor}_{channel_code}.DAT"
    )
    num_lines = 3600
    num_samples = 7200
    lon_res = fortran_grid_step(0.05)
    lat_res = fortran_grid_step(0.05)
    file_dtype = "<f4"
    output_dtype = np.float64
    variable_name = "surface_emissivity"

    def call(
        self,
        fnames,
        metadata_only=False,
        chans=None,
        area_def=None,
        self_register=False,
        xarray_obj=None,
        sensor=None,
        month=None,
    ):
        """Read surface emissivity for each channel at the requested points.

        See `FlatBinaryReaderPlugin.read_points` for the other arguments.
        GeoIPS requires `fnames`, but it is ignored: the reader finds its own
        data files in the ancillary data folder. Pass `fnames=None` when
        calling the reader yourself.

        Parameters
        ----------
        chans : list of str
            Channels to read, such as `["B11", "B13"]`. In a workflow, these
            are the step's `variables`.
        sensor : str, optional
            Sensor, such as `"abi"`. If not given, the `source_name`
            attribute of `xarray_obj` is used.
        month : int, optional
            Month, 1 to 12. If not given, the month of the `start_datetime`
            attribute of `xarray_obj` is used.

        Returns
        -------
        dict of xarray.Dataset
            `{"surface_emissivity": data, "METADATA": metadata}`. The data
            dataset holds `surface_emissivity_<channel>` for each channel,
            plus `latitude` and `longitude`.
        """
        if isinstance(chans, str):
            chans = [chans]
        if not chans:
            raise ValueError(
                f"{self.name} needs chans, the channels to read, such as ['B13']."
            )
        if fnames:
            LOG.info("%s ignores fnames and reads its own data files.", self.name)
        sensor = self.get_sensor(sensor, xarray_obj)
        month = self.get_month(month, xarray_obj)
        # Build every path first, so a bad channel fails before any reading.
        relative_paths = {
            channel: self.get_relative_path(sensor, channel, month) for channel in chans
        }

        results = {
            channel: self.read_points(
                metadata_only=metadata_only,
                area_def=area_def,
                xarray_obj=xarray_obj,
                self_register=self_register,
                relative_path=relative_path,
            )
            for channel, relative_path in relative_paths.items()
        }
        first_result = next(iter(results.values()))
        metadata = first_result["METADATA"]
        metadata.attrs["source_file_names"] = [
            Path(relative_path).name for relative_path in relative_paths.values()
        ]
        if metadata_only:
            return {"METADATA": metadata}

        # Keep the latitude and longitude of the first channel, then add one
        # variable per channel.
        data = first_result[self.variable_name].drop_vars(self.variable_name)
        for channel, result in results.items():
            data[f"{self.variable_name}_{channel}"] = result[self.variable_name][
                self.variable_name
            ]
        data.attrs = dict(metadata.attrs)
        return {self.variable_name: data, "METADATA": metadata}

    def get_sensor(self, sensor=None, xarray_obj=None):
        """Return the sensor name in upper case.

        The `sensor` argument wins over the `xarray_obj` `source_name`
        attribute. If both are given and they differ, the difference is
        logged.

        Parameters
        ----------
        sensor : str, optional
            Requested sensor.
        xarray_obj : xarray.Dataset, optional
            Main dataset, for its `source_name` attribute.

        Returns
        -------
        str
            Sensor name in upper case, such as `"ABI"`.

        Raises
        ------
        ValueError
            If neither input gives a sensor, or the sensor is not supported.
        """
        dataset_sensor = None
        if xarray_obj is not None:
            dataset_sensor = xarray_obj.attrs.get("source_name")
        if sensor is None:
            if dataset_sensor is None:
                raise ValueError(
                    f"{self.name} needs sensor, or xarray_obj with a source_name "
                    "attribute."
                )
            sensor = dataset_sensor
        elif (
            dataset_sensor is not None
            and str(sensor).upper() != str(dataset_sensor).upper()
        ):
            LOG.info(
                "Using sensor %s instead of the xarray_obj source_name %s.",
                sensor,
                dataset_sensor,
            )

        sensor = str(sensor).upper()
        if sensor not in SENSOR_SATELLITES:
            raise ValueError(
                f"{self.name} does not support sensor {sensor}. Supported sensors "
                f"are {', '.join(SENSOR_SATELLITES)}. Pass `sensor` if the data "
                "comes from one of them under another name."
            )
        return sensor

    def get_month(self, month=None, xarray_obj=None):
        """Return the month of the data.

        The `month` argument wins over the month of the `xarray_obj`
        `start_datetime` attribute. If both are given and they differ, the
        difference is logged.

        Parameters
        ----------
        month : int or str, optional
            Requested month, 1 to 12.
        xarray_obj : xarray.Dataset, optional
            Main dataset, for its `start_datetime` attribute.

        Returns
        -------
        int
            Month, 1 to 12.

        Raises
        ------
        ValueError
            If neither input gives a month, or the month is not 1 to 12.
        """
        dataset_month = None
        if xarray_obj is not None and "start_datetime" in xarray_obj.attrs:
            dataset_month = to_utc_datetime(xarray_obj.attrs["start_datetime"]).month
        if month is None:
            if dataset_month is None:
                raise ValueError(
                    f"{self.name} needs month, or xarray_obj with a start_datetime "
                    "attribute."
                )
            return dataset_month

        # int() also accepts "08", which YAML gives for `month: 08`.
        month = int(month)
        if not 1 <= month <= 12:
            raise ValueError(f"{self.name} needs a month from 1 to 12, not {month}.")
        if dataset_month is not None and month != dataset_month:
            LOG.info(
                "Using month %s instead of the xarray_obj start_datetime month %s.",
                month,
                dataset_month,
            )
        return month

    def get_relative_path(self, sensor, channel, month):
        """Return the data file for a sensor, channel and month.

        Parameters
        ----------
        sensor : str
            Sensor name in upper case, from `get_sensor`.
        channel : str
            Channel name, such as `"B13"`, in any case.
        month : int
            Month, 1 to 12.

        Returns
        -------
        str
            Path of the data file inside the ancillary data folder.

        Raises
        ------
        ValueError
            If the sensor has no such channel.
        """
        channel_codes = CHANNEL_CODES[sensor]
        channel_code = channel_codes.get(channel.upper())
        if channel_code is None:
            raise ValueError(
                f"{self.name} does not support {sensor} channel {channel}. "
                f"Supported channels are {', '.join(channel_codes)}."
            )
        return self.relative_path.format(
            sensor=sensor,
            month=month,
            satellite=SENSOR_SATELLITES[sensor],
            channel_code=channel_code,
        )


PLUGIN_CLASS = SurfaceEmissivityReaderPlugin
