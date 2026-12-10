    # # # This source code is subject to the license referenced at
    # # # https://github.com/NRLMMD-GEOIPS.

geoips_ancildat GeoIPS Plugin
=============================

[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

geoips_ancildat is a set of GeoIPS reader plugins for static ancillary data.
Each reader returns values from its dataset at the latitudes and longitudes
of your sector or satellite data.

| Reader                | What it reads                    | Data folder   |
| --------------------- | -------------------------------- | ------------- |
| `city_lights`         | City lights                      | `city_lights` |
| `land_sea_mask`       | Land/sea mask                    | `lw_mask`     |
| `elevation`           | Surface elevation                | `elevation`   |
| `surface_temperature` | MERRA hourly surface temperature | `merra`       |
| `surface_emissivity`  | Monthly mean surface emissivity  | `emiss`       |

The readers can be called on their own or used as steps in an Order-Based
Procflow (OBP) workflow. For background on plugins and workflows, see the
[GeoIPS documentation](https://nrlmmd-geoips.github.io/geoips/).

Why are there two Ancildats?
----------------------------

**Short answer:** you're looking at the new one, the latest and greatest! :\)

The original [ancildat](https://github.com/NRLMMD-GEOIPS/ancildat) is a
Fortran library with Python wrappers. It works, but installing it requires
`fortran_utils`, a Fortran compiler, and data paths set before the build,
because those paths are compiled into the library. Moving the data later
means rebuilding.

geoips_ancildat is pure Python. It reads the same data files with no build
step and finds the data path from the GeoIPS configuration at run time. Its
integration tests compare each reader against reference output captured from
the Fortran library, and the results match exactly. A few edge cases differ
on purpose; for example, NaN or infinite coordinates now return the fill
value (-999).

**Which one should you use?** geoips_ancildat, for all new work. The Fortran
package will stay available until the plugins that depend on it have been
migrated.

Installation
------------

geoips_ancildat requires GeoIPS. If GeoIPS is not installed yet, follow the
[GeoIPS installation instructions](https://github.com/NRLMMD-GEOIPS/geoips#installation).

**From PyPI**

```bash
pip install geoips_ancildat
```

**From source** (required for running the tests)

```bash
git clone https://github.com/NRLMMD-GEOIPS/geoips_ancildat
pip install -e geoips_ancildat
```

> NOTE: Don't skip the `-e` if you are developing this package!

To confirm that all five readers are in the GeoIPS plugin registry:

```bash
geoips list plugins -p geoips_ancildat
```

Environment variables
---------------------

The readers locate their data using `GEOIPS_ANCILDAT`. If it is unset,
GeoIPS defaults to `$GEOIPS_OUTDIRS/ancildat`.

```bash
export GEOIPS_ANCILDAT=/path/to/ancildat
```

On shared systems, point this at a common location so each user doesn't need
a separate copy. The value is read at run time and can be changed without
reinstalling.

Installing the ancillary data
-----------------------------

Install all five datasets into `$GEOIPS_ANCILDAT`:

```bash
geoips config install city_lights elevation emiss lw_mask merra -o "$GEOIPS_ANCILDAT"
```

Each dataset unpacks into the folder listed in the table above. The `-o`
option is required. Without it, `geoips config install` writes to
`$GEOIPS_TESTDATA_DIR`, which the readers do not search.

Testing
-------

The tests ship with the source repository, not the PyPI package, so use the
source install above. Then install the GeoIPS test dependencies (skip this if
GeoIPS was already installed with its `test` extra):

```bash
pip install "geoips[test]"
```

The unit tests do not need any ancillary data:

```bash
cd geoips_ancildat
pytest tests/unit_tests
```

The full suite requires the ancillary data. Along with the unit tests, it runs
integration tests that verify every data file is installed, compare each
reader against the Fortran reference output, and run each reader as a step in
an OBP workflow:

```bash
pytest tests
```

By default, a missing data file counts as a test failure. To skip those tests
instead, pass `--no-fail-on-missing-data`:

```bash
pytest tests --no-fail-on-missing-data
```

Contact
-------

Please send questions or problems to geoips@nrlmry.navy.mil.