import matplotlib.pyplot as plt
import numpy as np
from mathutils.SignalAnalysis import windowed_fft

def test_windowed_fft(tmp_path):
    out_file = tmp_path / "windowed_fft_two_sided.png"
    # Signal setup
    fs = 1000  # sampling rate in Hz
    t = np.arange(0, 1, 1/fs)
    din = np.sin(2*np.pi*50*t) + 0.5*np.sin(2*np.pi*120*t)

    # Two-sided FFT (DC centered)
    freq, fft_out = windowed_fft(din, 'hann', onesided=False, normalize='amplitude', fs=fs)
    plt.plot(freq, 20*np.log10(np.abs(fft_out)))
    plt.title("Two-Sided Windowed FFT (DC Centered, Hz Scale)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.grid(True)
    plt.savefig(out_file)
    plt.close()
    assert out_file.exists()

    # One-sided FFT
    out_file = tmp_path / "windowed_fft_one_sided.png"
    freq1, fft_out1 = windowed_fft(din, 'hann', onesided=True, normalize='energy', fs=fs)
    plt.plot(freq1, 20*np.log10(np.abs(fft_out1)))
    plt.title("One-Sided Windowed FFT (Energy-normalized)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.grid(True)
    plt.savefig(out_file)
    plt.close()
    assert out_file.exists()
