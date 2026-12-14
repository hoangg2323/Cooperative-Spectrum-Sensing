function [S, alpha, f] = commP25ssca(x, fs, df, dalpha)
% Simplified cyclic spectral density estimation (replaces MATLAB demo commP25ssca).
% S_x^alpha(f) ≈ |X(f - alpha/2)| * |X(f + alpha/2)| / N
%
% x      : input signal (column vector, length 1280)
% fs     : normalized sample rate (use 1)
% df     : frequency resolution (1/64)
% dalpha : cyclic-frequency resolution (1/64)
%
% Returns:
%   S(f_idx, alpha_idx) : spectral correlation matrix [Nf × Na]
%   alpha               : cyclic-frequency axis [1 × Na], starts at 0
%   f                   : frequency axis [Nf × 1], starts at 0

x = x(:);
N = length(x);

% Frequency axis:  0, df, 2*df, ..., 1  →  Nf = 65 when df=1/64
Nf = round(1/df) + 1;
f = linspace(0, 1, Nf)';

% Cyclic-frequency axis: 0, dalpha, ..., (Na-1)*dalpha  →  Na=128 when dalpha=1/64
Na = round(2 / dalpha);
alpha = linspace(0, (Na - 1) * dalpha, Na);

X = fft(x, N);
Xmag = abs(X);

% Vectorised index computation  (MATLAB broadcasts (Nf×1) + (1×Na) → Nf×Na)
k_f = round(f * N);                          % (Nf,1)  integer frequency bins
k_a = round(alpha * N / 2);                  % (1,Na)  half cyclic-frequency bins

k_plus  = mod(k_f + k_a, N) + 1;            % (Nf,Na)  1-based indices
k_minus = mod(k_f - k_a, N) + 1;            % (Nf,Na)

S = Xmag(k_minus) .* Xmag(k_plus) / N;      % (Nf,Na)
end
