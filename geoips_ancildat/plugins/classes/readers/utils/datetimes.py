# # # This source code is subject to the license referenced at
# # # https://github.com/NRLMMD-GEOIPS.

"""Time helpers shared by the readers."""

from datetime import datetime, timezone

# interface = None indicates to the GeoIPS interfaces that this is not a valid
# plugin, and this module will not be added to the GeoIPS plugin registry.
# This allows including python modules within the geoips/plugins directory
# that provide helper or utility functions to the geoips plugins, but are
# not full GeoIPS plugins on their own.
interface = None


def to_utc_datetime(value):
    """Return a time as a UTC datetime with no time zone attached.

    Parameters
    ----------
    value : datetime.datetime or str
        Time as a datetime, or as an ISO string such as
        `"2021-07-15T13:45:00Z"`. A time with no time zone is taken as UTC.

    Returns
    -------
    datetime.datetime
        The same time in UTC, with no time zone attached.
    """
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value
