import numpy as np


def Lin2dB(d, opt='p'):
    """
    Convert linear-scale values to decibels (dB).

    Parameters
    ----------
    d : array-like or float Linear-scale data (e.g., power or amplitude).
    opt : str, optional
        Conversion type:
        - 'p': treat `d` as power (default), use 10 * log10.
        - 'a': treat `d` as amplitude, use 20 * log10.

    Returns
    -------
    ndarray or float
        The input converted to decibels. Values of zero or negative
        input will result in -inf due to log10(0).

    Notes
    -----
    np.errstate(divide='ignore', invalid='ignore') is used to suppress
    runtime warnings for log(0) or invalid values.
    """
    dd = np.abs(d)
    with np.errstate(divide='ignore', invalid='ignore'):
        if opt == 'a':
            return 20 * np.log10(dd)
        else:
            return 10 * np.log10(dd)


def dB2Lin(d, opt='p'):
    """
    Convert decibel (dB) values to linear scale.

    Parameters
    ----------
    d : array-like or float Input in decibels (dB).
    opt : str, optional
        Conversion type:
        - 'p': convert dB (power) using 10^(d/10) (default).
        - 'a': convert dB (amplitude) using 10^(d/20).

    Returns
    -------
    ndarray or float
        The input converted from decibels to linear scale.
    """
    dd = d / 20 if opt == 'a' else d / 10
    return 10 ** dd

        
