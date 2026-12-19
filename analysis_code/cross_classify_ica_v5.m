function cross_classify_ica_v5(set_file, py_mne_dir, python_info_dir, out_dir, trigName)
% CROSS_CLASSIFY_ICA_V5  Apply TESA classifiers to identical decompositions.
% Blink detection requires both Fp1 and Fp2, matched case-insensitively.
%
% For each ICA round, both pipelines start with all epochs from the same
% Python pre-ICA data. The MATLAB TESA classifier is applied to:
%   1. the saved MNE-TESA decomposition ('python' source), and
%   2. a newly fitted MATLAB FastICA decomposition ('matlab' source).
%
% The output includes labels, component variance percentages, and matrices.
% Existing files are never overwritten or deleted.

    if nargin < 5 || isempty(trigName)
        trigName = '128';
    end
    script_dir = fileparts(mfilename('fullpath'));
    addpath(script_dir);
    % SET THESE: EEGLAB and FastICA installation directories. The TESA
    % directory is resolved automatically relative to this file.
    eeglab_dir = '/path/to/eeglab';
    fastica_dir = '/path/to/FastICA';
    tesa_dir = fullfile(fileparts(script_dir), 'TESA');
    addpath(eeglab_dir);
    addpath(fastica_dir);
    addpath(genpath(tesa_dir));
    if ~exist(out_dir, 'dir'), mkdir(out_dir); end

    [~, base_name, ~] = fileparts(set_file);
    eeglab('nogui');
    EEG = pop_loadset(set_file);
    EEG = pop_epoch(EEG, {trigName}, [-1 1], 'newname', 'Raw epochs', 'epochinfo', 'yes');
    EEG = pop_select(EEG, 'nochannel', {'Trigger'});
    EEG = pop_rmbase(EEG, [-500 -10], []);
    if isempty(EEG.epoch)
        EEG.epoch = struct('event', cell(1, EEG.trials));
    end
    for k = 1:EEG.trials
        EEG.epoch(k).eventepoch = k;
    end

    files = {'5_const_amp.mat', 'mne_EEG5'; '10_const_amp_2.mat', 'mne_EEG10'};
    sources = {'python', 'matlab'};
    for round_num = 1:2
        py_file = fullfile(py_mne_dir, files{round_num, 1});
        EEG_py = mne_to_eeglab_all(EEG, py_file, files{round_num, 2});
        for source_num = 1:2
            source = sources{source_num};
            out_file = fullfile(out_dir, sprintf('%s_%s_matlab_classifier_ica%d.mat', ...
                base_name, source, round_num));
            if exist(out_file, 'file')
                fprintf('Keeping existing output: %s\n', out_file);
                continue;
            end

            if strcmp(source, 'matlab')
                rng(42);
                EEG_ica = pop_tesa_fastica(EEG_py, 'approach', 'symm', ...
                    'g', 'tanh', 'stabilization', 'off');
            else
                info = load(fullfile(python_info_dir, sprintf('ica%d_info.mat', round_num)));
                EEG_ica = EEG_py;
                EEG_ica.icaweights = double(info.unmixing);
                EEG_ica.icasphere = eye(size(EEG_ica.data, 1));
                EEG_ica.icawinv = double(info.topographies);
                EEG_ica.icachansind = 1:size(EEG_ica.data, 1);
                EEG_ica.icaact = [];
            end

            unmixing = EEG_ica.icaweights * EEG_ica.icasphere;
            topographies = EEG_ica.icawinv;
            ch_names = {EEG_ica.chanlocs.labels};
            n_components = size(topographies, 2);
            if round_num == 1
                EEG_ica = compselect_ica1(EEG_ica);
            else
                EEG_ica = compselect_ica2(EEG_ica);
            end
            class_info = EEG_ica.icaCompClass.TESA1;
            labels = struct();
            labels.tmsMuscle = class_info.rejectTmsMuscle(:)';
            labels.blink = class_info.rejectBlink(:)';
            labels.lat_eye_move = class_info.rejectEyeMove(:)';
            labels.persistant_muscle = class_info.rejectMuscle(:)';
            labels.elecNoise = class_info.rejectElectrodeNoise(:)';
            comp_vars = class_info.compVars(:)';
            save(out_file, 'unmixing', 'topographies', 'ch_names', 'labels', ...
                'comp_vars', 'n_components', '-v7.3');
            fprintf('Saved %s classifier output: %s\n', source, out_file);
        end
    end
end

function EEG = compselect_ica1(EEG)
    EEG = pop_tesa_compselect_mod(EEG, ...
        'compCheck', 'off', 'remove', 'on', 'saveWeights', 'off', 'figSize', 'medium', ...
        'plotTimeX', [-200 500], 'plotFreqX', [1 100], 'freqScale', 'log', ...
        'tmsMuscle', 'on', 'tmsMuscleThresh', 8, 'tmsMuscleWin', [11 30], 'tmsMuscleFeedback', 'off', ...
        'blink', 'off', 'blinkThresh', 2.5, 'blinkElecs', {'Fp1', 'Fp2'}, 'blinkFeedback', 'off', ...
        'move', 'off', 'moveThresh', 2, 'moveElecs', {'F7', 'F8'}, 'moveFeedback', 'off', ...
        'muscle', 'off', 'muscleThresh', -0.31, 'muscleFreqIn', [7 70], 'muscleFreqEx', [48 52], 'muscleFeedback', 'off', ...
        'elecNoise', 'off', 'elecNoiseThresh', 4, 'elecNoiseFeedback', 'off');
end

function EEG = compselect_ica2(EEG)
    chans = {EEG.chanlocs.labels};
    requested_blink_elecs = {'Fp1', 'Fp2'};
    move_elecs = {'F7', 'F8'};
    blink_idx = find(ismember(upper(chans), upper(requested_blink_elecs)));
    blink_present = numel(blink_idx) == 2;
    blink_elecs = chans(blink_idx);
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

function EEG_out = mne_to_eeglab_all(template_EEG, mat_file, data_field)
% Load common channels while preserving every Python epoch.
    S = load(mat_file);
    if ~isfield(S, data_field)
        error('Field "%s" not found in %s', data_field, mat_file);
    end
    py_data = S.(data_field);
    if ndims(py_data) ~= 3
        error('Python data must be epochs x channels x time.');
    end
    py_data = permute(py_data, [2, 3, 1]) * 1e6;
    py_ch_names = S.ch_names;
    if ischar(py_ch_names)
        py_ch_names = cellstr(py_ch_names);
    elseif isstring(py_ch_names)
        py_ch_names = cellstr(py_ch_names);
    end
    py_orig = double(S.good_epochs_py(:)' + 1);

    templ_ch_names = {template_EEG.chanlocs.labels};
    [~, idx_in_py, idx_in_templ] = intersect(upper(py_ch_names), upper(templ_ch_names), 'stable');
    py_data = py_data(idx_in_py, :, :);
    EEG_new = template_EEG;
    EEG_new.data = py_data;
    EEG_new.nbchan = size(py_data, 1);
    EEG_new.trials = size(py_data, 3);
    EEG_new.pnts = size(py_data, 2);
    EEG_new.chanlocs = template_EEG.chanlocs(idx_in_templ);
    EEG_new.icaweights = [];
    EEG_new.icasphere = [];
    EEG_new.icawinv = [];
    EEG_new.icaact = [];
    EEG_new.icachansind = [];

    if isfield(template_EEG.epoch, 'eventepoch')
        mat_orig = [template_EEG.epoch.eventepoch];
    else
        mat_orig = 1:template_EEG.trials;
    end
    [present, idx_in_mat_epoch] = ismember(py_orig, mat_orig);
    if ~all(present)
        error('Python epochs are missing from the MATLAB template.');
    end
    if ~isempty(template_EEG.epoch)
        EEG_new.epoch = template_EEG.epoch(idx_in_mat_epoch);
        all_event_inds = [];
        for k = 1:length(EEG_new.epoch)
            all_event_inds = [all_event_inds, EEG_new.epoch(k).event]; %#ok<AGROW>
        end
        event_inds_kept = unique(all_event_inds);
        EEG_new.event = template_EEG.event(event_inds_kept);
        map = zeros(1, max(event_inds_kept));
        map(event_inds_kept) = 1:length(event_inds_kept);
        % Realign event latencies after epoch selection and resampling.
        for k = 1:length(EEG_new.epoch)
            original_event_inds = template_EEG.epoch(idx_in_mat_epoch(k)).event;
            for j = 1:length(original_event_inds)
                original_event_idx = original_event_inds(j);
                within_epoch_latency = template_EEG.event(original_event_idx).latency ...
                    - (py_orig(k) - 1) * template_EEG.pnts;
                new_event_idx = map(original_event_idx);
                EEG_new.event(new_event_idx).latency = (k - 1) * EEG_new.pnts ...
                    + (within_epoch_latency - 1) * (EEG_new.pnts / template_EEG.pnts) + 1;
                EEG_new.epoch(k).event(j) = new_event_idx;
            end
        end
    end
    EEG_new.srate = template_EEG.srate * (EEG_new.pnts / template_EEG.pnts);
    if isfield(EEG_new, 'times') && length(EEG_new.times) ~= EEG_new.pnts
        EEG_new.times = linspace(EEG_new.xmin, EEG_new.xmax, EEG_new.pnts) * 1000;
    end
    EEG_out = EEG_new;
end
