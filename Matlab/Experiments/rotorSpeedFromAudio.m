%% rotor_speed_from_audio.m
% Shaft speed of a BLDC + propeller from a microphone recording (no tachometer).
%
% Propeller noise is periodic at the blade-pass frequency f_bp = Nb*f_shaft, so its
% spectrum is a comb of lines at k*f_bp. Instead of taking the largest peak of one
% long FFT, this script uses the whole comb:
%   1) short-time spectra with a short window (Lw ~ 0.1 s instead of 0.4 s)
%   2) whitening: each spectrum in dB above its local noise floor, so the room noise
%      at low frequency does not dominate
%   3) harmonic sum  S(f0,t) = sum_{k=1..K} Sw(k*f0, t)  on a fine f0 grid; the high
%      harmonics move k times faster than f0, which sharpens the peak in f0
%   4) the ridge of S(f0,t) is extracted as one continuous path (dynamic programming
%      with a slew-rate limit), so isolated noise peaks cannot hijack the estimate
%   5) parabolic interpolation around the ridge for sub-grid resolution
% Base MATLAB only (no toolboxes).

clear; clc; close all;

%% Settings
file     = 'motor_sound_0p1_0p15_v2.m4a';
T0       = 5.4;       % start of analysis interval [s, recording time]
dT       = 3.0;       % length of analysis interval [s]
Nb       = 2;         % propeller blades: f_bp = Nb * f_shaft
fbp_lim  = [28 56];   % [Hz] search range of the blade-pass frequency; keep it narrower
                      %      than one octave so f_bp/2 and 2*f_bp are excluded
K        = 8;         % number of blade-pass harmonics in the sum
Lw       = 0.10;      % [s] analysis window: shorter = sharper transients, noisier steady state
dt_out   = 0.01;      % [s] output sample time of t_sim / w_sim
max_rate = 200;       % [Hz/s] largest slew rate of f_bp allowed along the ridge
lambda   = 2;         % ridge smoothness penalty (0 = only the slew-rate limit)
floor_bw = 30;        % [Hz] width of the moving average that estimates the noise floor
f0_step  = 0.05;      % [Hz] grid step of the f_bp search (refined by interpolation)
show_old = true;      % overlay the original 0.4 s FFT-peak estimate

%% Load, cut (with margins), low-pass and decimate to ~2 kHz
[y, Fs] = audioread(file);
y   = mean(y, 2);                                    % stereo -> mono
pad = max(0.3, Lw);                                  % [s] margin for the windows
i1  = max(1, round((T0 - pad)*Fs) + 1);
i2  = min(numel(y), round((T0 + dT + pad)*Fs) + 1);
x   = y(i1:i2) - mean(y(i1:i2));
t0  = (i1 - 1)/Fs;                                   % recording time of x(1)

fmax = 1.1*K*fbp_lim(2);                             % highest frequency needed [Hz]
Nf   = 2^nextpow2(2*numel(x));
X    = fft(x, Nf);
f    = (0:Nf-1)'*Fs/Nf;
X(f > fmax & f < Fs - fmax) = 0;                     % zero-phase low-pass
xl   = real(ifft(X));
M    = max(1, floor(Fs/(4*fmax)));
Fd   = Fs/M;
xd   = xl(1:M:numel(x));

%% Short-time spectra, whitened (dB above local noise floor)
t_sim = 0:dt_out:dT;                                 % time from T0 [s]
nt    = numel(t_sim);
L     = 2*round(Lw*Fd/2) + 1;                        % odd window length
w     = 0.5 - 0.5*cos(2*pi*(1:L)'/(L + 1));          % Hann
c     = round((T0 + t_sim - t0)*Fd) + 1;             % centre sample of each frame
Nfft  = 2^nextpow2(16*L);                            % zero padding: smooth spectra
P     = abs(fft(xd((1:L)' - (L+1)/2 + c).*w, Nfft)).^2;
P     = P(1:Nfft/2+1, :);
df    = Fd/Nfft;
fb    = (0:Nfft/2)'*df;

lp    = 10*log10(P + 1e-12*max(P(:)));
ker   = ones(2*round(floor_bw/df/2) + 1, 1);
lfl   = conv2(lp, ker, 'same')./conv2(ones(size(lp)), ker, 'same');   % noise floor [dB]
Sw    = max(lp - lfl, 0);                            % dB above floor

%% Harmonic sum on a fine grid of the blade-pass frequency
f0 = (fbp_lim(1):f0_step:fbp_lim(2))';
ns = numel(f0);
Hs = zeros(ns, nt);
for k = 1:K
    pos = k*f0/df + 1;                               % fractional bin index of k*f0
    i0  = floor(pos);
    a   = pos - i0;
    Hs  = Hs + (1 - a).*Sw(i0, :) + a.*Sw(i0 + 1, :);
end

%% Ridge as one continuous path (dynamic programming / Viterbi)
m    = max(1, ceil(max_rate*dt_out/f0_step));        % max grid steps between frames
offs = -m:m;
pen  = lambda*(offs/m).^2;
Hn   = Hs./max(std(Hs, 0, 1), eps);                  % each frame on the same scale
acc  = Hn(:, 1);
back = zeros(ns, nt, 'int16');
for i = 2:nt
    best = -inf(ns, 1);
    arg  = zeros(ns, 1);
    for q = 1:numel(offs)
        d   = offs(q);                               % predecessor state = j + d
        src = -inf(ns, 1);
        if d >= 0
            src(1:ns-d) = acc(1+d:ns);
        else
            src(1-d:ns) = acc(1:ns+d);
        end
        v = src - pen(q);
        b = v > best;
        best(b) = v(b);
        arg(b)  = d;
    end
    acc = best + Hn(:, i);
    back(:, i) = arg;
end
j = zeros(1, nt);
[~, j(nt)] = max(acc);
for i = nt:-1:2
    j(i-1) = j(i) + double(back(j(i), i));
end

% parabolic refinement around the ridge
jj  = min(max(j, 2), ns - 1);
y0  = Hs(sub2ind([ns nt], jj - 1, 1:nt));
y1  = Hs(sub2ind([ns nt], jj,     1:nt));
y2  = Hs(sub2ind([ns nt], jj + 1, 1:nt));
den = y0 - 2*y1 + y2;
dj  = zeros(1, nt);
ok  = den < 0;
dj(ok) = 0.5*(y0(ok) - y2(ok))./den(ok);
dj  = min(max(dj, -0.5), 0.5);
fbp = reshape(f0(jj), 1, []) + dj*f0_step;           % blade-pass frequency [Hz]
w_sim = 2*pi*fbp/Nb;                                 % shaft speed [rad/s]

%% Plots
figure('Color', 'w');
subplot(3,1,1);
imagesc(t_sim, f0, Hs./max(Hs, [], 1)); axis xy; hold on;
plot(t_sim, fbp, 'w', 'LineWidth', 1);
ylabel('f_{bp} (Hz)');
title(sprintf('Harmonic sum of %d blade-pass harmonics (normalised per frame) and extracted ridge', K));

subplot(3,1,2);
kf = fb <= fmax;
imagesc(t_sim, fb(kf), Sw(kf, :)); axis xy; caxis([0 15]); hold on;
plot(t_sim, (1:K)'*fbp, 'c', 'LineWidth', 0.5);
ylabel('Frequency (Hz)');
title('Whitened spectrogram (dB above floor) with k \times f_{bp}');

subplot(3,1,3);
plot(t_sim, w_sim, 'b', 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('Shaft speed (rad/s)'); grid on;
title(sprintf('Shaft speed, L_w = %.0f ms', 1e3*Lw));
colormap(parula);

clearvars -except t_sim w_sim;
% save sound_sim