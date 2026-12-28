"""What several files of tests need."""

import pytest


@pytest.fixture(scope="session")
def survey_images():
    """For tests that need the images of `bolide corpus fetch`. Without them, they are left out."""
    # Not everybody who runs some of the tests has all that this one needs.
    from bolide import probes

    try:
        probes._survey_images()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
