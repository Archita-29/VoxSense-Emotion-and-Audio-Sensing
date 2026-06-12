import numpy as np

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595.0) - 1)


def dct(x, type=2, axis=-1, norm='ortho'):
    # Simple (non-fft) DCT-II implementation sufficient for MFCC sizes
    x = np.asarray(x)
    N = x.shape[axis]
    n = np.arange(N)
    k = n.reshape((N, 1))
    theta = np.pi * (2 * n + 1) * k / (2.0 * N)
    cos_mat = np.cos(theta)
    result = np.tensordot(cos_mat, x, axes=(1, axis))
    if norm == 'ortho':
        result[0] *= np.sqrt(1.0 / (4 * N)) * 2
        result[1:] *= np.sqrt(1.0 / (2 * N)) * 2
    return result


def lifter(cepstra, L=22):
    if L > 0:
        nframes, ncoeff = cepstra.shape
        n = np.arange(ncoeff)
        lift = 1 + (L / 2.0) * np.sin(np.pi * n / L)
        return cepstra * lift
    else:
        return cepstra


def mfcc(signal, samplerate, winlen=0.025, winstep=0.01, numcep=13,
         nfilt=26, nfft=512, lowfreq=0, highfreq=None):
    # Pre-emphasis
    pre_emph = 0.97
    signal = np.append(signal[0], signal[1:] - pre_emph * signal[:-1])

    # Convert from seconds to samples
    winlen_samples = int(round(winlen * samplerate))
    winstep_samples = int(round(winstep * samplerate))

    # Framing
    signal_length = len(signal)
    if signal_length <= winlen_samples:
        num_frames = 1
    else:
        num_frames = 1 + int(np.ceil((1.0 * signal_length - winlen_samples) / winstep_samples))

    pad_length = int((num_frames - 1) * winstep_samples + winlen_samples)
    zeros = np.zeros((pad_length - signal_length,))
    pad_signal = np.concatenate((signal, zeros))

    indices = (np.tile(np.arange(0, winlen_samples), (num_frames, 1)) +
               np.tile(np.arange(0, num_frames * winstep_samples, winstep_samples), (winlen_samples, 1)).T)
    frames = pad_signal[indices.astype(np.int32, copy=False)]

    # Window
    frames *= np.hamming(winlen_samples)

    # FFT and power spectrum
    mag_frames = np.absolute(np.fft.rfft(frames, nfft))
    pow_frames = ((1.0 / nfft) * (mag_frames ** 2))

    # Filter banks
    highfreq = highfreq or samplerate / 2
    low_mel = hz_to_mel(lowfreq)
    high_mel = hz_to_mel(highfreq)
    mel_points = np.linspace(low_mel, high_mel, nfilt + 2)
    hz_points = mel_to_hz(mel_points)
    bin = np.floor((nfft + 1) * hz_points / samplerate).astype(int)

    fbank = np.zeros((nfilt, int(nfft / 2 + 1)))
    for m in range(1, nfilt + 1):
        f_m_minus = bin[m - 1]
        f_m = bin[m]
        f_m_plus = bin[m + 1]

        if f_m == f_m_minus:
            continue
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - bin[m - 1]) / (bin[m] - bin[m - 1])
        if f_m_plus == f_m:
            continue
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (bin[m + 1] - k) / (bin[m + 1] - bin[m])

    filter_banks = np.dot(pow_frames, fbank.T)
    # Numerical stability
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    filter_banks = 20 * np.log10(filter_banks)

    # MFCCs via DCT
    cepstra = dct(filter_banks, type=2, axis=1, norm='ortho')[:, :numcep]
    cepstra = lifter(cepstra, L=22)

    return cepstra
