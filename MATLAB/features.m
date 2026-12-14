% Run the function to generate dataset for training

script_dir = fileparts(mfilename('fullpath'));
dataset_root = fullfile(script_dir, 'dataset');
if ~exist([dataset_root '\signal1'], 'dir'), mkdir([dataset_root '\signal1']); end
if ~exist([dataset_root '\signal0'], 'dir'), mkdir([dataset_root '\signal0']); end

for SNR=-20:1:5
    fprintf('SNR = %d dB\n', SNR);
    for i=1:1:200
        if mod(i,2) == 1
            [t,signal] = QPSK(400);
        else
            [t,signal] = eightPSK(400);
        end

        [energy_feature_0,energy_feature_1] = energy_feature(signal,SNR);
        [power_feature_1,power_feature_0] = spectrum(signal,SNR);
        [cs_feature_1,cs_feature_0] = cs_feature(signal,SNR);

        feature_1 = [energy_feature_1 power_feature_1 cs_feature_1];
        feature_0 = [energy_feature_0 power_feature_0 cs_feature_0];
        
        feature = feature_1;
        filename = strcat('SNR_',num2str(SNR),'_Signal1_',num2str(i),'.mat');
        save([dataset_root '\signal1\' filename], 'feature');
        
        feature = feature_0;
        filename = strcat('SNR_',num2str(SNR),'_Signal0_',num2str(i),'.mat');
        save([dataset_root '\signal0\' filename], 'feature');
    end
end
fprintf('Dataset generation complete.\n');


