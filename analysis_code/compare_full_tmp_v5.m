function compare_full_tmp_v5(set_file, py_mne_dir, ind_out_dir, cum_out_dir, trigName)
% COMPARE_FULL_TMP_V5  Full MATLAB chain plus epoch-preserving injection.
%
%   compare_full_tmp_v5(set_file, py_mne_dir, ind_out_dir, cum_out_dir, trigName)
%
%   Saves a new cumulative MATLAB TESA chain and all forward hybrid outputs
%   beneath the supplied scratch directories. Original dataset outputs are
%   never touched. ICA 2 blink detection requires both Fp1 and Fp2, matched
%   case-insensitively.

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
    if exist(eeglab_dir, 'dir'), addpath(eeglab_dir); else, warning('EEGLAB directory not found: %s', eeglab_dir); end
    if exist(fastica_dir, 'dir'), addpath(fastica_dir); else, warning('FastICA directory not found: %s', fastica_dir); end
    if exist(tesa_dir, 'dir'), addpath(genpath(tesa_dir)); else, warning('TESA directory not found: %s', tesa_dir); end

    if ~exist(ind_out_dir, 'dir'), mkdir(ind_out_dir); end
    if ~exist(cum_out_dir, 'dir'), mkdir(cum_out_dir); end

    [~, base_name, ~] = fileparts(set_file);
    base_name = char(base_name);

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

    EEG_original_chanlocs = EEG.chanlocs;
    EEG_epoch_template = EEG;
    good_epochs = 1:EEG.trials;
    save_cumulative_step(EEG, 1, base_name, cum_out_dir, good_epochs);

    % ----------------------------------------------------------------------
    % 2. Step table: step_number, description, cumulative function (in-memory
    %    only, to evolve the template EEG), Python file (prev step), field,
    %    individual function
    % ----------------------------------------------------------------------
    steps = {
        2, 'constant_amplitude_1', ...
            @(EEG) pop_tesa_removedata(EEG, [-2 15], [], {trigName}), ...
            '1_epochs.mat', 'mne_EEG1', ...
            @(EEG) pop_tesa_removedata(EEG, [-2 15], [], {trigName});
        3, 'cubic_interp_1', ...
            @(EEG) pop_tesa_interpdata(EEG, 'cubic', [1 1]), ...
            '1b_const_amp.mat', 'mne_EEG1b', ...
            @(EEG) pop_tesa_interpdata(EEG, 'cubic', [1 1]);
        4, 'resample', ...
            @(EEG) pop_resample(EEG, 1000), ...
            '2_epochs_cubic.mat', 'mne_EEG2', ...
            @(EEG) pop_resample(EEG, 1000);
        5, 'faster', ...
            @(EEG) faster_processing(EEG, 3), ...
            '3_epochs_resample.mat', 'mne_EEG3', ...
            @(EEG) faster_processing(EEG, 3);
        6, 'constant_amplitude_2', ...
            @(EEG) pop_tesa_removedata(EEG, [-2 15]), ...
            '4_bad_ch.mat', 'mne_EEG4', ...
            @(EEG) pop_tesa_removedata(EEG, [-2 15]);
        7, 'ica1', ...
            @(EEG) ica_step_1(EEG), ...
            '5_const_amp.mat', 'mne_EEG5', ...
            @(EEG) ica_step_1(EEG);
        8, 'linear_interp', ...
            @(EEG) linear_interp_step(EEG), ...
            '6_ICA_1.mat', 'mne_EEG6', ...
            @(EEG) linear_interp_step(EEG);
        9, 'bandpass', ...
            @(EEG) pop_tesa_filtbutter(EEG, 1, 100, 4, 'bandpass'), ...
            '7_linear_interp.mat', 'mne_EEG7', ...
            @(EEG) pop_tesa_filtbutter(EEG, 1, 100, 4, 'bandpass');
        10, 'notch', ...
            @(EEG) pop_tesa_filtbutter(EEG, 48, 52, 4, 'bandstop'), ...
            '8_bandpass.mat', 'mne_EEG8', ...
            @(EEG) pop_tesa_filtbutter(EEG, 48, 52, 4, 'bandstop');
        11, 'constant_amplitude_3', ...
            @(EEG) pop_tesa_removedata(EEG, [-2 15]), ...
            '9_notch.mat', 'mne_EEG9', ...
            @(EEG) pop_tesa_removedata(EEG, [-2 15]);
        12, 'ica2', ...
            @(EEG) ica_step_2(EEG), ...
            '10_const_amp_2.mat', 'mne_EEG10', ...
            @(EEG) ica_step_2(EEG);
        13, 'cubic_interp_2', ...
            @(EEG) pop_tesa_interpdata(EEG, 'cubic', [1 1]), ...
            '11_ICA_2.mat', 'mne_EEG11', ...
            @(EEG) pop_tesa_interpdata(EEG, 'cubic', [1 1]);
        14, 'channel_interp', ...
            @(EEG) pop_interp(EEG, EEG_original_chanlocs, 'spherical'), ...
            '12_epochs_cubic.mat', 'mne_EEG12', ...
            @(EEG) pop_interp(EEG, EEG_original_chanlocs, 'spherical');
        15, 'avg_ref', ...
            @(EEG) pop_reref(EEG, []), ...
            '13_interp_ch.mat', 'mne_EEG13', ...
            @(EEG) pop_reref(EEG, []);
    };

    % ----------------------------------------------------------------------
    % 3. Process individual steps (cumulative chain evolves in memory only)
    % ----------------------------------------------------------------------
    for s = 1:size(steps, 1)
        step_num = steps{s, 1};
        cum_fun  = steps{s, 3};
        py_file  = fullfile(py_mne_dir, steps{s, 4});
        py_field = steps{s, 5};
        ind_fun  = steps{s, 6};

        % --- Individual step (using the complete original epoch template) ---
        if exist(py_file, 'file')
            try
                save_individual_step(step_num, base_name, ind_out_dir, ...
                            py_file, py_field, EEG_epoch_template, ind_fun);
            catch ME
                fprintf('ERROR in individual step %d (file %s): %s\n', step_num, py_file, ME.message);
                fprintf('%s\n', ME.getReport('extended', 'hyperlinks', 'off'));
            end
        else
            warning('Python file not found: %s', py_file);
        end

        % --- Cumulative step (saved only beneath the new v5 scratch root) ---
        EEG = cum_fun(EEG);
        if isfield(EEG, 'epoch') && ~isempty(EEG.epoch) && isfield(EEG.epoch, 'eventepoch')
            good_epochs = [EEG.epoch.eventepoch];
        else
            good_epochs = 1:EEG.trials;
        end
        save_cumulative_step(EEG, step_num, base_name, cum_out_dir, good_epochs);
        if step_num == 7 || step_num == 12
            save_own_ica_info(EEG, step_num, base_name, cum_out_dir);
        end
        if step_num == 12
            blink_detection_enabled = isfield(EEG, 'blinkDetectionEnabled') && EEG.blinkDetectionEnabled;
            if isfield(EEG, 'blinkDetectionElecs')
                blink_detection_elecs = EEG.blinkDetectionElecs;
            else
                blink_detection_elecs = {};
            end
            policy_file = fullfile(cum_out_dir, sprintf('%s_ica2_policy.mat', base_name));
            save(policy_file, 'blink_detection_enabled', 'blink_detection_elecs', '-v7.3');
        end
    end

    fprintf('Finished full MATLAB and individual processing for %s\n', base_name);
end

function save_cumulative_step(EEG, step_num, base_name, save_dir, good_epochs)
    fname = fullfile(save_dir, sprintf('%s_cumulative_step%d.mat', base_name, step_num));
    data = EEG.data;
    ch_names = {EEG.chanlocs.labels};
    srate = EEG.srate;
    if isfield(EEG, 'times') && ~isempty(EEG.times)
        times = EEG.times;
    else
        times = [];
    end
    save(fname, 'data', 'ch_names', 'good_epochs', 'srate', 'times', '-v7.3');
    fprintf('Saved cumulative step %d to %s\n', step_num, fname);
end

function save_own_ica_info(EEG, step_num, base_name, save_dir)
    round_num = 1;
    if step_num == 12, round_num = 2; end
    unmixing = EEG.preRemovalUnmixing;
    topographies = EEG.preRemovalTopographies;
    ch_names = {EEG.chanlocs.labels};
    class_info = EEG.icaCompClass.TESA1;
    labels = struct();
    labels.tmsMuscle = class_info.rejectTmsMuscle(:)';
    labels.blink = class_info.rejectBlink(:)';
    labels.lat_eye_move = class_info.rejectEyeMove(:)';
    labels.persistant_muscle = class_info.rejectMuscle(:)';
    labels.elecNoise = class_info.rejectElectrodeNoise(:)';
    comp_vars = class_info.compVars(:)';
    n_components = size(topographies, 2);
    fname = fullfile(save_dir, sprintf('%s_own_ica%d_info.mat', base_name, round_num));
    save(fname, 'unmixing', 'topographies', 'ch_names', 'labels', ...
        'comp_vars', 'n_components', '-v7.3');
    fprintf('Saved actual-pipeline ICA %d information to %s\n', round_num, fname);
end

% -------------------------------------------------------------------------
% Helper: save_individual_step
% -------------------------------------------------------------------------
function EEG_out = save_individual_step(step_num, base_name, save_dir, ...
    python_mat_file, python_data_field, template_EEG, step_fun)
    fname = fullfile(save_dir, sprintf('%s_individual_step%d.mat', base_name, step_num));
    if exist(fname, 'file')
        fprintf('Keeping existing individual step %d: %s\n', step_num, fname);
        EEG_out = [];
        return;
    end

    % Load Python data into EEG struct (using mne_to_eeglab)
    EEG_py = mne_to_eeglab(template_EEG, python_mat_file, python_data_field, @(x)x, {});

    % TESA cubic interpolation requires the tmscut metadata normally retained
    % from the preceding constant-amplitude step. Generate that metadata on a
    % copy so the Python input data themselves remain unchanged. Also retain
    % the converted event types: tesa_removedata converts numeric event types
    % to strings, and tesa_interpdata cannot match tmscut's string event names
    % against the original numeric events.
    if step_num == 3 || step_num == 13
        EEG_meta = pop_tesa_removedata(EEG_py, [-2 15]);
        EEG_py.tmscut = EEG_meta.tmscut;
        EEG_py.event = EEG_meta.event;
    end

    % Apply the MATLAB step
    EEG_out = feval(step_fun, EEG_py);

    % Determine kept original epochs (1-based)
    if isfield(EEG_out, 'epoch') && ~isempty(EEG_out.epoch) && isfield(EEG_out.epoch, 'eventepoch')
        good_epochs = [EEG_out.epoch.eventepoch];
    else
        good_epochs = 1:EEG_out.trials;
    end

    % Save
    data = EEG_out.data;
    ch_names = {EEG_out.chanlocs.labels};
    srate = EEG_out.srate;
    if isfield(EEG_out, 'times') && ~isempty(EEG_out.times)
        times = EEG_out.times;
    else
        times = [];
    end
    save(fname, 'data', 'ch_names', 'good_epochs', 'srate', 'times', '-v7.3');
    fprintf('Saved individual step %d to %s\n', step_num, fname);
end

% -------------------------------------------------------------------------
% Helper: mne_to_eeglab
% -------------------------------------------------------------------------
function EEG_out = mne_to_eeglab(template_EEG, mat_file, data_field, step_fun, step_args)
% MNE_TO_EEGLAB  Load Python .mat into EEGLAB, aligning channels and epochs.
%                Uses common channels and preserves all Python epochs.

    % Load Python data
    S = load(mat_file);
    if ~isfield(S, data_field)
        error('Field "%s" not found in %s', data_field, mat_file);
    end
    py_data = S.(data_field);          % expected: (epochs, channels, time)

    if ndims(py_data) ~= 3
        error('Python data must be 3D: epochs x channels x time');
    end

    % Permute to EEGLAB orientation: channels x time x epochs
    py_data = permute(py_data, [2, 3, 1]);

    % Convert volts -> microvolts (EEGLAB convention)
    py_data = py_data * 1e6;

    % Get channel names and kept epochs from Python
    if ~isfield(S, 'ch_names')
        error('Python .mat must contain ch_names field');
    end
    py_ch_names = S.ch_names;
    if ischar(py_ch_names)
        py_ch_names = cellstr(py_ch_names);
    elseif isstring(py_ch_names)
        py_ch_names = cellstr(py_ch_names);
    end

    if ~isfield(S, 'good_epochs_py')
        error('Python .mat must contain good_epochs_py');
    end
    py_orig = S.good_epochs_py(:)' + 1;   % 0-based -> 1-based row vector
    py_orig = double(py_orig);

    % Find common channels (case-insensitive)
    templ_ch_names = {template_EEG.chanlocs.labels};
    py_upper = upper(py_ch_names);
    templ_upper = upper(templ_ch_names);
    [~, idx_in_py, idx_in_templ] = intersect(py_upper, templ_upper, 'stable');

    % Subset Python data to common channels
    py_data = py_data(idx_in_py, :, :);
    n_chans_new = size(py_data, 1);

    % Preserve every Python epoch. The individual-injection design requires
    % both branches to start from identical Python input; intersecting with
    % the MATLAB template would instead remove different epochs in the two
    % branches whenever FASTER epoch rejection differed.
    if isfield(template_EEG.epoch, 'eventepoch')
        mat_orig = [template_EEG.epoch.eventepoch];
    else
        mat_orig = 1:template_EEG.trials;
    end

    [python_epochs_present, idx_in_mat_epoch] = ismember(py_orig, mat_orig);
    if ~all(python_epochs_present)
        error('Python epochs are missing from the MATLAB template.');
    end
    n_trials_new = size(py_data, 3);

    % Build new EEG struct
    EEG_new = template_EEG;
    EEG_new.data = py_data;
    EEG_new.nbchan = n_chans_new;
    EEG_new.trials = n_trials_new;
    EEG_new.pnts   = size(py_data, 2);
    EEG_new.chanlocs = template_EEG.chanlocs(idx_in_templ);

    % Clear stale ICA fields: the template's ICA decomposition refers to
    % different data/channels and is invalid for the hybrid data (it breaks
    % eeg_checkset/eeg_interp when channel counts differ).
    EEG_new.icaweights  = [];
    EEG_new.icasphere   = [];
    EEG_new.icawinv     = [];
    EEG_new.icaact      = [];
    EEG_new.icachansind = [];

    % Subset epoch/event structures and realign event latencies to the new
    % flattened epoch series. Original latencies include the rejected epochs.
    if ~isempty(template_EEG.epoch)
        EEG_new.epoch = template_EEG.epoch(idx_in_mat_epoch);
        all_event_inds = [];
        for k = 1:length(EEG_new.epoch)
            if isfield(EEG_new.epoch(k), 'event')
                all_event_inds = [all_event_inds, EEG_new.epoch(k).event];
            end
        end
        event_inds_kept = unique(all_event_inds);
        EEG_new.event = template_EEG.event(event_inds_kept);

        map = zeros(1, max(event_inds_kept));
        map(event_inds_kept) = 1:length(event_inds_kept);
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

    % Update sampling rate and times after Python resampling. Keeping the
    % original 10-kHz rate here would scale time windows and filter settings
    % incorrectly for the 1-kHz Python inputs.
    EEG_new.srate = template_EEG.srate * (EEG_new.pnts / template_EEG.pnts);
    if isfield(EEG_new, 'times') && length(EEG_new.times) ~= EEG_new.pnts
        EEG_new.times = linspace(EEG_new.xmin, EEG_new.xmax, EEG_new.pnts) * 1000;
    end

    % Apply the requested step (if any)
    EEG_out = feval(step_fun, EEG_new, step_args{:});
end

% -------------------------------------------------------------------------
% Helper: faster_processing
% -------------------------------------------------------------------------
function EEG = faster_processing(EEG, thres)
    eeg_chan_inds = 1:EEG.nbchan;
    n_epochs = size(EEG.data, 3);
    n_chans = length(eeg_chan_inds);

    % Channel metrics
    chan_metrics = zeros(n_chans, 4);
    for ch = 1:n_chans
        chan_metrics(ch,1) = var(EEG.data(ch,:));
    end
    corr_mat = corrcoef(EEG.data(eeg_chan_inds,:)');
    chan_metrics(:,2) = (sum(corr_mat,2) - 1) / (n_chans - 1);
    for ch = 1:n_chans
        chan_metrics(ch,3) = hurst_exponent(EEG.data(ch,:));
    end
    for ch = 1:n_chans
        chan_metrics(ch,4) = kurtosis(EEG.data(ch,:)) - 3;
    end

    bad_chan_by_metric = false(n_chans, 4);
    for m = 1:4
        met = chan_metrics(:,m);
        med = median(met);
        sd = std(met);
        if sd == 0, sd = eps; end
        bad_chan_by_metric(:,m) = abs(met - med) > thres * sd;
    end
    bad_chan_mask = any(bad_chan_by_metric, 2);
    bad_chan_indices = eeg_chan_inds(bad_chan_mask);
    EEG.badChans = {EEG.chanlocs(bad_chan_indices).labels};
    EEG.badchans = EEG.badChans;

    good_chan_inds = setdiff(eeg_chan_inds, bad_chan_indices);
    n_good = length(good_chan_inds);

    % Epoch metrics
    ch_means_all = zeros(n_good, n_epochs);
    for ep = 1:n_epochs
        epoch_data = EEG.data(good_chan_inds,:,ep);
        ch_means_all(:,ep) = mean(epoch_data, 2);
    end
    overall_ch_means = mean(ch_means_all, 2);

    epoch_metrics = zeros(n_epochs, 3);
    for ep = 1:n_epochs
        epoch_data = EEG.data(good_chan_inds,:,ep);
        amp_range = max(epoch_data, [], 2) - min(epoch_data, [], 2);
        epoch_metrics(ep,1) = mean(amp_range);
        ch_means_ep = ch_means_all(:,ep);
        dev_vec = ch_means_ep - overall_ch_means;
        epoch_metrics(ep,2) = mean(dev_vec);
        ch_var = var(epoch_data, 0, 2);
        epoch_metrics(ep,3) = mean(ch_var);
    end

    bad_epoch_by_metric = false(n_epochs, 3);
    for m = 1:3
        met = epoch_metrics(:,m);
        med = median(met);
        sd = std(met);
        if sd == 0, sd = eps; end
        bad_epoch_by_metric(:,m) = abs(met - med) > thres * sd;
    end
    bad_epoch_mask = any(bad_epoch_by_metric, 2);
    bad_epochs = find(bad_epoch_mask);

    original_epochs = 1:n_epochs;
    kept_epochs = setdiff(original_epochs, bad_epochs);

    % Mark bad epochs and remove them
    EEG.badTr = bad_epochs;
    if ~isempty(EEG.badTr)
        EEG.badTrList = EEG.badTr;
        EEG.badTrCount = numel(EEG.badTr);
        EEG = pop_rejepoch(EEG, EEG.badTr, 0);
    else
        EEG.badTrList = [];
        EEG.badTrCount = 0;
    end

    % Remove bad channels
    EEG = pop_select(EEG, 'nochannel', EEG.badChans);

    % After rejection, update epoch.eventepoch with original indices
    if ~isempty(EEG.epoch)
        for k = 1:length(EEG.epoch)
            EEG.epoch(k).eventepoch = kept_epochs(k);
        end
    end
end

% -------------------------------------------------------------------------
% Helper: ica_step_1
% -------------------------------------------------------------------------
function EEG = ica_step_1(EEG)
    rng(42);
    EEG = pop_tesa_fastica(EEG, 'approach','symm','g','tanh','stabilization','off');
    EEG.preRemovalUnmixing = EEG.icaweights * EEG.icasphere;
    EEG.preRemovalTopographies = EEG.icawinv;
    EEG = pop_tesa_compselect_mod(EEG, ...
        'compCheck','off','remove','on','saveWeights','off','figSize','medium', ...
        'plotTimeX',[-200 500],'plotFreqX',[1 100],'freqScale','log', ...
        'tmsMuscle','on','tmsMuscleThresh',8,'tmsMuscleWin',[11 30],'tmsMuscleFeedback','off', ...
        'blink','off','blinkThresh',2.5,'blinkElecs',{'Fp1','Fp2'},'blinkFeedback','off', ...
        'move','off','moveThresh',2,'moveElecs',{'F7','F8'},'moveFeedback','off', ...
        'muscle','off','muscleThresh',-0.31,'muscleFreqIn',[7 70],'muscleFreqEx',[48 52],'muscleFeedback','off', ...
        'elecNoise','off','elecNoiseThresh',4,'elecNoiseFeedback','off');
end

% -------------------------------------------------------------------------
% Helper: ica_step_2
% -------------------------------------------------------------------------
function EEG = ica_step_2(EEG)
    rng(42);
    EEG = pop_tesa_fastica(EEG, 'approach','symm','g','tanh','stabilization','off');
    EEG.preRemovalUnmixing = EEG.icaweights * EEG.icasphere;
    EEG.preRemovalTopographies = EEG.icawinv;

    chans = {EEG.chanlocs.labels};
    requested_blink_elecs = {'Fp1','Fp2'};
    move_elecs  = {'F7','F8'};

    % v5: require both electrodes, but accept case differences and pass the
    % actual channel labels to TESA.
    blink_idx = find(ismember(upper(chans), upper(requested_blink_elecs)));
    blink_present = numel(blink_idx) == 2;
    blink_elecs = chans(blink_idx);
    move_present  = all(ismember(move_elecs, chans));
    EEG.blinkDetectionEnabled = blink_present;
    EEG.blinkDetectionElecs = blink_elecs;

    options = {'compCheck','off','remove','on','saveWeights','off','figSize','medium', ...
        'plotTimeX',[-200 500],'plotFreqX',[1 100],'freqScale','log', ...
        'tmsMuscle','on','tmsMuscleThresh',8,'tmsMuscleWin',[11 30],'tmsMuscleFeedback','off'};

    if blink_present
        options = [options, {'blink','on','blinkThresh',2.5,'blinkElecs',blink_elecs,'blinkFeedback','off'}];
    else
        options = [options, {'blink','off'}];
        warning('Both Fp1 and Fp2 are required - disabling blink detection.');
    end

    if move_present
        options = [options, {'move','on','moveThresh',2,'moveElecs',move_elecs,'moveFeedback','off'}];
    else
        options = [options, {'move','off'}];
        warning('Lateral eye movement electrodes missing - disabling move detection.');
    end

    % Muscle and electrode noise always on (they don't rely on specific electrodes)
    options = [options, {'muscle','on','muscleThresh',-0.31,'muscleFreqIn',[7 70],'muscleFreqEx',[48 52],'muscleFeedback','off', ...
                         'elecNoise','on','elecNoiseThresh',4,'elecNoiseFeedback','off'}];

    EEG = pop_tesa_compselect_mod(EEG, options{:});
end

% -------------------------------------------------------------------------
% Helper: linear_interp_step
% -------------------------------------------------------------------------
function EEG = linear_interp_step(EEG)
    EEG = pop_tesa_removedata(EEG, [-2 15]);
    EEG = pop_tesa_interpdata(EEG, 'linear', [1 1]);
end
