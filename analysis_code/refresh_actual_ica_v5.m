function refresh_actual_ica_v5()
% Refresh actual-MATLAB ICA metadata without rerunning preprocessing.
%
% Uses the saved pre-removal decompositions and the corresponding untouched
% cumulative pre-ICA data. Only v5 actual_ica_info outputs are replaced. The
% v5 paired-Fp1/Fp2 blink policy is applied during classification.

repo = '/home/alexander/Code/snakecode/mne-tesa-paper';
data_root = '/media/alexander/T7/xnat_eeglab_mne';
info_root = fullfile(repo, 'analysis_outputs_ica_comp_v2', 'ica_info');
out_root = fullfile(repo, 'analysis_outputs_v5', 'actual_ica_info');
addpath(fullfile(repo, 'analysis_code'));
addpath('/home/alexander/Programs/matlab_path/eeglab');
addpath('/home/alexander/Programs/matlab_path/FastICA');
addpath(genpath(fullfile(repo, 'TESA')));
eeglab('nogui');

subjects = dir(info_root);
subjects = subjects([subjects.isdir] & ~startsWith({subjects.name}, '.'));
for i = 1:numel(subjects)
    subject = subjects(i).name;
    out_dir = fullfile(out_root, subject);
    if ~exist(out_dir, 'dir'), mkdir(out_dir); end
    for round_num = 1:2
        old_file = fullfile(info_root, subject, sprintf('%s_matlab_own_ica%d.mat', subject, round_num));
        step_num = 6;
        if round_num == 2, step_num = 11; end
        cumulative_file = fullfile(data_root, subject, 'cumulative', ...
            sprintf('%s_cumulative_step%d.mat', subject, step_num));
        old = load(old_file);
        S = load(cumulative_file);

        EEG = eeg_emptyset();
        EEG.data = S.data;
        EEG.nbchan = size(EEG.data, 1);
        EEG.pnts = size(EEG.data, 2);
        EEG.trials = size(EEG.data, 3);
        EEG.times = S.times;
        EEG.xmin = EEG.times(1) / 1000;
        EEG.xmax = EEG.times(end) / 1000;
        EEG.srate = S.srate;
        EEG.chanlocs = cell2struct(S.ch_names(:), {'labels'}, 2);
        EEG.epoch = [];
        EEG.event = [];

        [~, old_order, data_order] = intersect(upper(old.ch_names), upper(S.ch_names), 'stable');
        if numel(old_order) ~= numel(old.ch_names)
            error('Channel mismatch for %s ICA %d', subject, round_num);
        end
        unmixing = old.unmixing(:, old_order);
        topographies = old.topographies(old_order, :);
        EEG.data = EEG.data(data_order, :, :);
        raw = pop_loadset(fullfile(data_root, subject, sprintf('%s.set', subject)));
        [~, ~, raw_order] = intersect(upper(S.ch_names), upper({raw.chanlocs.labels}), 'stable');
        EEG.chanlocs = raw.chanlocs(raw_order(data_order));
        EEG.icaweights = unmixing;
        EEG.icasphere = eye(EEG.nbchan);
        EEG.icawinv = topographies;
        EEG.icachansind = 1:EEG.nbchan;
        activations = unmixing * reshape(EEG.data, EEG.nbchan, []);
        EEG.icaact = reshape(activations, size(unmixing, 1), EEG.pnts, EEG.trials);

        if round_num == 1
            EEG = compselect_ica1_v5(EEG);
        else
            EEG = compselect_ica2_v5(EEG);
        end
        class_info = EEG.icaCompClass.TESA1;
        labels = struct();
        labels.tmsMuscle = class_info.rejectTmsMuscle(:)';
        labels.blink = class_info.rejectBlink(:)';
        labels.lat_eye_move = class_info.rejectEyeMove(:)';
        labels.persistant_muscle = class_info.rejectMuscle(:)';
        labels.elecNoise = class_info.rejectElectrodeNoise(:)';
        comp_vars = class_info.compVars(:)';
        ch_names = S.ch_names(data_order);
        n_components = size(topographies, 2);
        out_file = fullfile(out_dir, sprintf('%s_own_ica%d_info.mat', subject, round_num));
        save(out_file, 'unmixing', 'topographies', 'ch_names', 'labels', ...
            'comp_vars', 'n_components', '-v7.3');
        fprintf('Refreshed %s ICA %d (%d components)\n', subject, round_num, n_components);
    end
end
end

function EEG = compselect_ica1_v5(EEG)
    EEG = pop_tesa_compselect_mod(EEG, ...
        'compCheck', 'off', 'remove', 'on', 'saveWeights', 'off', 'figSize', 'medium', ...
        'plotTimeX', [-200 500], 'plotFreqX', [1 100], 'freqScale', 'log', ...
        'tmsMuscle', 'on', 'tmsMuscleThresh', 8, 'tmsMuscleWin', [11 30], 'tmsMuscleFeedback', 'off', ...
        'blink', 'off', 'move', 'off', 'muscle', 'off', 'elecNoise', 'off');
end

function EEG = compselect_ica2_v5(EEG)
    chans = {EEG.chanlocs.labels};
    requested = {'Fp1', 'Fp2'};
    blink_idx = find(ismember(upper(chans), upper(requested)));
    blink_elecs = chans(blink_idx);
    blink_present = numel(blink_elecs) == 2;
    move_elecs = {'F7', 'F8'};
    move_present = all(ismember(move_elecs, chans));
    options = {'compCheck', 'off', 'remove', 'on', 'saveWeights', 'off', 'figSize', 'medium', ...
        'plotTimeX', [-200 500], 'plotFreqX', [1 100], 'freqScale', 'log', ...
        'tmsMuscle', 'on', 'tmsMuscleThresh', 8, 'tmsMuscleWin', [11 30], 'tmsMuscleFeedback', 'off'};
    if blink_present
        options = [options, {'blink', 'on', 'blinkThresh', 2.5, 'blinkElecs', blink_elecs, 'blinkFeedback', 'off'}];
    else
        options = [options, {'blink', 'off'}];
    end
    if move_present
        options = [options, {'move', 'on', 'moveThresh', 2, 'moveElecs', move_elecs, 'moveFeedback', 'off'}];
    else
        options = [options, {'move', 'off'}];
    end
    options = [options, {'muscle', 'on', 'muscleThresh', -0.31, ...
        'muscleFreqIn', [7 70], 'muscleFreqEx', [48 52], 'muscleFeedback', 'off', ...
        'elecNoise', 'on', 'elecNoiseThresh', 4, 'elecNoiseFeedback', 'off'}];
    EEG = pop_tesa_compselect_mod(EEG, options{:});
end
