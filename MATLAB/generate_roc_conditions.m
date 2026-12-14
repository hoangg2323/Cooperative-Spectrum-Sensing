% Generate independent evaluation data for ROC curves under three conditions.
%
% Conditions at a fixed nominal SNR:
%   awgn              - AWGN only, without Rayleigh fading
%   rayleigh          - Rayleigh fading followed by AWGN
%   noise_uncertainty - Rayleigh fading with actual SNR varied by +/-1 dB

clear;
rng(2026);

snr_nominal = -10;
n_samples = 200;
base_dir = fullfile(fileparts(mfilename('fullpath')), 'roc_conditions');
conditions = {'awgn', 'rayleigh', 'noise_uncertainty'};

for c = 1:length(conditions)
    condition_dir = fullfile(base_dir, conditions{c});
    signal1_dir = fullfile(condition_dir, 'signal1');
    signal0_dir = fullfile(condition_dir, 'signal0');
    if ~exist(signal1_dir, 'dir'), mkdir(signal1_dir); end
    if ~exist(signal0_dir, 'dir'), mkdir(signal0_dir); end
end

for c = 1:length(conditions)
    condition = conditions{c};
    fprintf('Condition: %s\n', condition);

    for i = 1:n_samples
        if strcmp(condition, 'awgn')
            use_rayleigh = false;
            effective_snr = snr_nominal;
        elseif strcmp(condition, 'rayleigh')
            use_rayleigh = true;
            effective_snr = snr_nominal;
        else
            use_rayleigh = true;
            effective_snr = snr_nominal + (2 * rand() - 1);
        end

        if mod(i, 2) == 1
            [~, signal] = QPSK(400, use_rayleigh);
        else
            [~, signal] = eightPSK(400, use_rayleigh);
        end

        [energy_feature_0, energy_feature_1] = energy_feature(signal, effective_snr);
        [power_feature_1, power_feature_0] = spectrum(signal, effective_snr);
        [cs_feature_1, cs_feature_0] = cs_feature(signal, effective_snr);

        feature = [energy_feature_1 power_feature_1 cs_feature_1];
        save(fullfile(base_dir, condition, 'signal1', sprintf('Signal1_%d.mat', i)), 'feature');

        feature = [energy_feature_0 power_feature_0 cs_feature_0];
        save(fullfile(base_dir, condition, 'signal0', sprintf('Signal0_%d.mat', i)), 'feature');
    end
end

metadata = struct('snr_nominal', snr_nominal, 'n_samples_per_class', n_samples, ...
    'noise_uncertainty_db', 1, 'random_seed', 2026);
save(fullfile(base_dir, 'metadata.mat'), 'metadata');
fprintf('ROC condition datasets saved in %s\n', base_dir);
