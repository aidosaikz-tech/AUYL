"""Synthesizes music + SFX for the clock film, in sync with the timeline in index.html.
Writes clock.wav (48 kHz stereo)."""
import numpy as np, wave, math, sys

SR = 48000
GAIN_DB = float(sys.argv[2]) if len(sys.argv) > 2 else -5.0
DUR = 14.0
N = int(SR * DUR)
rng = np.random.default_rng(3)
L = np.zeros(N); R = np.zeros(N)
SEND = np.zeros((2, N))  # reverb send

# ---- timeline (mirrors index.html) ----
C0, CT, T_ACC, T_STOP = 36521.5, 129600, 6.5, 10.0
def clock_sec(t):
    if t < T_ACC: return C0 + t
    base = C0 + T_ACC
    if t < T_STOP:
        u = (t - T_ACC) / (T_STOP - T_ACC)
        return base + (CT - base) * (1 - math.cos(math.pi * u ** 1.6)) / 2 + (t - T_ACC) * (1 - u) ** 2
    return CT + (t - T_STOP)

def put(sig, t, gain=1.0, pan=0.0, send=0.0):
    i = int(t * SR)
    if i >= N: return
    sig = sig[: N - i]
    gl, gr = gain * math.cos((pan + 1) * math.pi / 4) * 1.414, gain * math.sin((pan + 1) * math.pi / 4) * 1.414
    L[i:i + len(sig)] += sig * gl; R[i:i + len(sig)] += sig * gr
    if send:
        SEND[0, i:i + len(sig)] += sig * gl * send; SEND[1, i:i + len(sig)] += sig * gr * send

def tt(d): return np.arange(int(d * SR)) / SR
def midi(n): return 440 * 2 ** ((n - 69) / 12)

def onepole_hp(x, a=0.95):
    y = np.empty_like(x); prev_x = 0; prev_y = 0
    for i, v in enumerate(x):
        prev_y = a * (prev_y + v - prev_x); prev_x = v; y[i] = prev_y
    return y

# ---- sound atoms ----
def tick(hi=True):
    t = tt(0.06)
    f = 3400 if hi else 2500
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 140) * 0.6
    s += np.sin(2 * np.pi * f * 1.51 * t) * np.exp(-t * 200) * 0.3
    n = rng.standard_normal(len(t)) * np.exp(-t * 600)
    s += np.diff(np.concatenate([[0], n])) * 0.5
    s += np.sin(2 * np.pi * 180 * t) * np.exp(-t * 90) * 0.35  # body
    return s

def pluck(freq, d=1.2, bright=1.0):
    t = tt(d)
    s = np.zeros_like(t)
    for k, a in enumerate([1, .5, .28, .14, .08], 1):
        s += a * np.sin(2 * np.pi * freq * k * t) * np.exp(-t * (4 + k * 3 * bright))
    return s * np.minimum(1, t / 0.003)

def bell(freq, d=4.0):
    t = tt(d)
    s = np.zeros_like(t)
    for r, a, dec in [(0.5, .5, .6), (1, 1, .9), (2.0, .55, 1.4), (2.76, .45, 1.8), (4.07, .25, 2.6), (5.4, .2, 3.5), (8.9, .08, 5)]:
        s += a * np.sin(2 * np.pi * freq * r * t + r) * np.exp(-t * dec)
    return s * np.minimum(1, t / 0.002)

def kick(d=0.5, f0=150, f1=45):
    t = tt(d)
    f = f1 + (f0 - f1) * np.exp(-t * 30)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 7) + 0.3 * rng.standard_normal(len(t)) * np.exp(-t * 200)

def hat(d=0.08):
    t = tt(d); n = rng.standard_normal(len(t))
    n = np.diff(np.concatenate([[0], np.diff(np.concatenate([[0], n]))]))
    return n * np.exp(-t * 60) * 0.25

def noise_sweep(d, f0, f1, env):
    """band-ish noise sweep: sum of random-phase sines around a moving center"""
    t = tt(d); s = np.zeros_like(t)
    fc = f0 * (f1 / f0) ** (t / d)
    for k in range(40):
        off = 2 ** (rng.uniform(-0.6, 0.6))
        ph = 2 * np.pi * np.cumsum(fc * off) / SR + rng.uniform(0, 6.28)
        s += np.sin(ph)
    return s / 40 * 3 * env(t / d)

# ---- music ----
BPM = 120
chords = [(0, [57, 60, 64, 69]), (2, [53, 57, 60, 65]), (4, [48, 55, 60, 64]), (6, [55, 59, 62, 67]),
          (8, [52, 56, 59, 64]), (10, [53, 57, 60, 64]), (12, [48, 55, 62, 64, 67])]
pad_env_global = lambda t: 0.25 + 0.75 * min(1, max(0, (t - 2.5) / 3))
for idx, (t0, notes) in enumerate(chords):
    d = 2.6 if idx < len(chords) - 1 else DUR - t0
    t = tt(d)
    att = np.minimum(1, t / 0.35); rel = np.minimum(1, (d - t) / 0.5)
    if idx == len(chords) - 1: rel = np.clip((DUR - 0.05 - (t0 + t)) / 1.6, 0, 1)
    for j, n in enumerate(notes):
        f = midi(n)
        s = np.zeros_like(t)
        for k, a in enumerate([1, .35, .18, .09], 1):
            for det in (-0.12, 0.12):
                s += a * np.sin(2 * np.pi * f * k * (1 + det / 100 * k) * t + j + k)
        lfo = 1 + 0.15 * np.sin(2 * np.pi * 0.3 * t + j)
        sig = s * att * rel * lfo * 0.022 * pad_env_global(t0)
        if 8 <= t0 < 10: sig *= np.linspace(1, 0.4, len(t))  # make room for riser
        put(sig, t0, pan=(j - 1.5) * 0.35, send=0.6)

# bass from S2
bass_roots = {0: 45, 2: 41, 4: 36, 6: 43, 8: 40, 10: 41, 12: 36}
for b in np.arange(4.0, 10.0, 0.5 if True else 0.25):
    root = bass_roots[int(b // 2) * 2]
    step = 0.25 if b >= 6.5 else 0.5
    for sub in np.arange(b, b + 0.5, step):
        t = tt(0.45); f = midi(root)
        s = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t)) * np.exp(-t * 6)
        put(s * np.minimum(1, t / 0.005), sub, gain=0.16)
for b in [10.0, 12.0]:
    t = tt(2.0); f = midi(bass_roots[int(b)])
    put(np.sin(2 * np.pi * f * t) * np.exp(-t * 1.2) * np.minimum(1, t / 0.01), b, gain=0.2)

# drums in S3
for b in np.arange(6.5, 10.0, 0.5):
    put(kick(), b, gain=0.42)
for b in np.arange(6.75, 10.0, 0.5): put(hat(), b, gain=0.6, pan=0.3)
for b in np.arange(8.5, 9.75, 0.125): put(hat(0.05), b, gain=0.35, pan=-0.3)

# ---- SFX ----
# clock ticks (where the second hand actually ticks)
ts = np.arange(0, DUR, 0.0005)
cs = np.array([clock_sec(x) for x in ts])
fl = np.floor(cs)
cross = ts[1:][np.diff(fl) > 0]
last = -1; hi = True; nt = 0
for c in cross:
    if abs(c - T_STOP) < 0.02: continue
    if c - last < 0.035: continue
    vel = 1.0 if c < T_ACC + 0.6 or c > T_STOP else max(0.25, 1 - (c - T_ACC) / 3.5)
    put(tick(hi) * vel, c, gain=0.5, pan=0.1 if hi else -0.1, send=0.15)
    hi = not hi; last = c; nt += 1
print('ticks', nt)

# S1 -> S2 whoosh (camera pull-back)
put(noise_sweep(1.1, 300, 2400, lambda u: np.sin(np.pi * u) ** 2), 2.3, gain=0.22, send=0.3)
# rim spring "ting"
put(bell(midi(81), 1.5) * 0.25, 3.05, gain=0.35, pan=-0.2, send=0.5)
# minute-track sweep zip
put(noise_sweep(0.75, 1500, 6000, lambda u: np.sin(np.pi * u) * 0.5), 3.3, gain=0.12, pan=0.3)
# numeral landings: pentatonic plucks on 1/16 grid
pent = [69, 72, 74, 76, 79, 81, 84, 86, 88, 91, 93]
for k, n in enumerate(pent):
    t0 = 4.0 + k * 0.125
    put(pluck(midi(n), 0.9) * (1 - k * 0.04), t0, gain=0.16, pan=math.sin(k) * 0.5, send=0.45)
    put(tick(True) * 0.4, t0, gain=0.25)
# hand clicks
for t0 in (5.5, 5.75, 6.0):
    put(tick(False), t0, gain=0.45, send=0.2); put(pluck(midi(57), 0.4), t0, gain=0.08)
# riser S3
put(noise_sweep(3.45, 200, 5000, lambda u: (u ** 2.2)), 6.5, gain=0.24, send=0.3)
t = tt(3.45); f = 110 * (8 ** (t / 3.45)); put(np.sin(2 * np.pi * np.cumsum(f) / SR) * (t / 3.45) ** 2 * 0.25, 6.5, gain=0.5)
# duck before impact
k0, k1 = int(9.9 * SR), int(10.0 * SR)
ramp = np.linspace(1, 0.05, k1 - k0); L[k0:k1] *= ramp; R[k0:k1] *= ramp; SEND[:, k0:k1] *= ramp
# impact at 10.0
t = tt(1.6); f = 40 + 60 * np.exp(-t * 8)
put(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2), 10.0, gain=0.8)
n = rng.standard_normal(int(0.5 * SR)); put(n * np.exp(-tt(0.5) * 14) * 0.5, 10.0, gain=0.5, send=0.6)
put(bell(midi(72), 4.0), 10.0, gain=0.22, send=0.8)
put(bell(midi(79), 3.0), 10.0, gain=0.1, pan=0.3, send=0.8)
# letters landing
for i in range(5):
    put(pluck(midi(64 + [0, 3, 5, 7, 10][i]), 0.5, 2) * 0.6, 10.55 + i * 0.07, gain=0.12, pan=0.2 + i * 0.1, send=0.4)
# subtitle words
for t0, n in [(11.0, 76), (11.5, 79), (12.0, 84)]:
    put(pluck(midi(n), 1.6), t0, gain=0.2, pan=0.35, send=0.7)
put(bell(midi(84), 2.5), 12.0, gain=0.07, pan=0.35, send=0.8)

# ---- reverb (FFT convolution) ----
irl = int(2.4 * SR); ti = np.arange(irl) / SR
for ch in range(2):
    ir = rng.standard_normal(irl) * np.exp(-ti * 2.6)
    ir[: int(0.012 * SR)] = 0
    nfft = 1 << int(np.ceil(np.log2(N + irl)))
    wet = np.fft.irfft(np.fft.rfft(SEND[ch], nfft) * np.fft.rfft(ir, nfft), nfft)[:N] * 0.06
    if ch == 0: L += wet
    else: R += wet

mix = np.stack([L, R], 1)
# soft clip + normalize
mix = np.tanh(mix * 1.1) / np.tanh(1.1)
mix *= 0.89 / np.max(np.abs(mix))
# loudness trim toward ~-14 LUFS (measured with ffmpeg ebur128)
mix *= 10 ** (GAIN_DB / 20)
fo = int(0.25 * SR); mix[-fo:] *= np.linspace(1, 0, fo)[:, None]
out = (mix * 32767).astype(np.int16)
with wave.open(sys.argv[1] if len(sys.argv) > 1 else 'clock.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(out.tobytes())
print('ok')
