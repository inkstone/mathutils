import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import get_window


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

def windowed_fft(din, window, length=-1, onesided=False, normalize='amplitude', fs=1.0):
    """
    Compute the FFT of an input signal after applying a window,
    with optional amplitude/energy normalization and real frequency scaling.

    Parameters
    ----------
    din : array_like
        Input signal array (real or complex).
    window : str, tuple, or array_like
        Window specification compatible with scipy.signal.get_window().
        Examples: 'hann', 'hamming', ('kaiser', 8), etc.
        Can also be a precomputed array of same length as din.
    length : int, optional
        FFT length. If < 0, defaults to len(din).
    onesided : bool, optional
        If True, return only the positive-frequency (one-sided) spectrum.
        If False, return two-sided spectrum with DC at the center (fftshifted).
    normalize : {'none', 'amplitude', 'energy'}, optional
        - 'none'       : No normalization.
        - 'amplitude'  : Divide by sum(window) → preserves single-tone amplitude.
        - 'energy'     : Divide by sqrt(sum(window**2)) → preserves power/energy.
    fs : float, optional
        Sampling rate in Hz. Default is 1.0 (normalized frequency).

    Returns
    -------
    freq : ndarray
        Frequency bins in Hz corresponding to the FFT result.
        Range:
          - For two-sided: [-fs/2, fs/2)
          - For one-sided: [0, fs/2)
    fft_out : ndarray
        Complex FFT of the windowed signal, appropriately shifted/scaled.
    """
    din = np.asarray(din)
    n = len(din)
    nfft = n if length < 0 else length

    # --- 1. Generate or validate window ---
    if isinstance(window, (str, tuple)):
        win = get_window(window, n)
    else:
        win = np.asarray(window)
        if len(win) != n:
            raise ValueError("Custom window array must have the same length as din")

    # --- 2. Apply window ---
    windowed = din * win

    # --- 3. Compute FFT ---
    fft_raw = np.fft.fft(windowed, n=nfft)

    # --- 4. Apply normalization ---
    if normalize == 'amplitude':
        fft_raw /= np.sum(win)
    elif normalize == 'energy':
        fft_raw /= np.sqrt(np.sum(win**2))
    elif normalize not in ('none', None):
        raise ValueError("normalize must be 'none', 'amplitude', or 'energy'")

    # --- 5. Frequency axis and reordering ---
    if onesided:
        # One-sided (positive frequencies)
        half = nfft // 2 + 1
        freq = np.fft.fftfreq(nfft, d=1/fs)[:half]
        fft_out = fft_raw[:half]
    else:
        # Two-sided, DC-centered
        freq = np.fft.fftshift(np.fft.fftfreq(nfft, d=1/fs))
        fft_out = np.fft.fftshift(fft_raw)

    return freq, fft_out


def empirical_cdf(x):
    """
    Compute the empirical CDF (Cumulative Distribution Function) of a sample array.

    Parameters
    ----------
    x : array_like
        Input data samples.

    Returns
    -------
    x_sorted : ndarray
        Sorted version of input samples.
    y_cdf : ndarray
        Cumulative probabilities corresponding to x_sorted, ranging from 1/n to 1.
    """
    x_sorted = np.sort(x)    
    y_cdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
    return x_sorted, y_cdf


def empirical_cdf_func(samples):
    """
    Create an empirical CDF function from data samples.

    Parameters
    ----------
    samples : array_like
        Input data samples.

    Returns
    -------
    cdf_func : function
        A callable function cdf_func(x) that returns the estimated cumulative
        probability at any value x, based on the empirical CDF.

        Values below the smallest sample will return 0,
        and values above the largest sample will return 1.
    """
    x_sorted = np.sort(samples)    
    y_cdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
    
    # Create an interpolation function mapping x_sorted → y_cdf
    # bounds_error=False ensures queries outside data range won't raise errors
    # fill_value=(0, 1) clamps CDF to 0 below min(x) and 1 above max(x)
    cdf_func = interp1d(x_sorted, y_cdf, bounds_error=False, fill_value=(0, 1))
    
    return cdf_func
