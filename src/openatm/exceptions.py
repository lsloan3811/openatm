"""openatm exception types.

Every error openatm raises on purpose derives from :class:`OpenAtmError`, so
application code can catch the package's expected failures in one place while
unrelated Python errors still propagate. Each class also derives from the
built-in exception it replaces (``KeyError``, ``ValueError``,
``FileNotFoundError``, ``RuntimeError``), so existing ``except`` clauses keep
working.
"""

from __future__ import annotations


class OpenAtmError(Exception):
    """Base class for all openatm-defined exceptions."""


class OpenAtmConfigurationError(OpenAtmError, ValueError):
    """Raised when a model option or argument is invalid.

    Examples: an unknown ``sampling`` mode, an unknown space-weather preset, or
    an :class:`~openatm.AtmosphereStack` asked for a field that does not exist.
    """


class SiteLookupError(OpenAtmError, KeyError):
    """Raised by :func:`~openatm.get_site` for a site name it does not know."""

    def __str__(self) -> str:  # KeyError would quote the message
        return str(self.args[0]) if self.args else ""


class ClimatologyNotFoundError(OpenAtmError, FileNotFoundError):
    """Raised when a climatology name or path cannot be resolved to a usable file.

    The message lists the climatologies that are available locally and the
    ones that can be downloaded.
    """


class DataDownloadError(OpenAtmError, RuntimeError):
    """Raised when a published climatology cannot be downloaded or fails its
    SHA-256 check."""


class EarthdataAuthError(OpenAtmError, RuntimeError):
    """Raised when NASA Earthdata refuses the MERRA-2 download credentials."""
