from typing import Tuple

import numpy as np

def shift_bit_length(x):
    return 1<<(x-1).bit_length()

def autocorrelation(R: np.ndarray, numSTD: float=2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ Computes the autocorrelation of a signal using the FFT. Inspired by Matlabs implementation "autocorr"

    Args:
        R (np.ndarray): Signal
        numSTD (float): Specify the confidence bounds. Defaults to 2.0

    Returns:
        Tuple[np.ndarray, np.ndarray]: Autocorrelation, lags and confidence interval
    """
    # Necessary information for computing FFT
    ln = len(R)
    nfft = shift_bit_length(ln)
    # Find mean
    muR = np.mean(R)
    # Determine autocorrelation using FFT
    f = np.fft.fft(R - muR, nfft)
    r = np.real(np.fft.ifft(np.real(f * f.conjugate())))
    # Move the 0'th lag to the middle of the returned array
    r = np.concatenate([r[(nfft>>1):nfft], r[0:(nfft>>1)]])
    # Normalize
    r = r/r[nfft>>1]
    sigmaNMA = np.sqrt(1/ln)
    bounds = sigmaNMA*np.array([-numSTD, numSTD])
    lags = np.arange(-(nfft>>1), (nfft>>1), 1)
    return r, lags, bounds


def crosscorrelation(R: np.ndarray, M: np.ndarray, numSTD: float=2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ Computes the crosscorrelation of two signals using FFT. Inspired by Matlabs implementation "crosscorr"
    The two signals must have the same length

    Args:
        R (np.ndarray): The first signal
        M (np.ndarray): The second signal
        numSTD (_type_): Specify the confidence bounds. Defaults to 2.0.

    Returns:
        Tuple[np.ndarray, np.ndarray]: The crosscorrelation function, lags and the confidence interval.
    """
    # Determine mean and length of vectors along with nearest power of two
    muR = np.mean(R)
    muM = np.mean(M)
    ln = len(R)
    nfft = shift_bit_length(ln)
    # Determine autocorrelation using FFT
    fR = np.fft.fft(R - muR, nfft)
    rR = np.real(np.fft.ifft(np.real(fR * fR.conjugate())))
    fM = np.fft.fft(M - muM, nfft)
    rM = np.real(np.fft.ifft(np.real(fM * fM.conjugate())))
    # Roll once negative and flip - this is how Matlab computes the below inverse FFT
    rRM = np.flip(np.roll(np.real(np.fft.ifft(fM * fR.conjugate())), -1))
    # Correct indexing and presenting lag at middle of returned vector
    idx = np.concatenate([np.arange(ln, -1, -1), np.arange(nfft - 1, (nfft - ln - 1), -1)])
    # Index and normalize using covariance, (correlation function)
    rRM = rRM[idx]
    rRM = rRM/(np.sqrt(rR[0])*np.sqrt(rM[0]))
    # Determine bounds
    sigmaNMA = np.sqrt(1/ln)
    bounds = sigmaNMA*np.array([-numSTD, numSTD])
    lags = np.arange(-ln, ln + 1, 1)
    return rRM, lags, bounds