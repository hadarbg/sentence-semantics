import numpy as np
import matplotlib.pyplot as plt

def concatenate_trials(inputFeatures):
    inputFeatures_concat = np.empty((0, inputFeatures[0].shape[1]))
    orig_trial_len = []
    for i in range(len(inputFeatures)):
        inputFeatures_concat = np.concatenate((inputFeatures_concat, inputFeatures[i]), axis=0)
        orig_trial_len.append(np.shape(inputFeatures[i])[0])
    return inputFeatures_concat, orig_trial_len

def remove_magnitude_artifacts(inputFeatures_concat, std_thresh_factor=10):

    n_features = np.shape(inputFeatures_concat)[1]

    for feat in range(n_features):
        feature_signal = inputFeatures_concat[:,feat]
        feat_mean = np.mean(feature_signal)
        feature_signal = feature_signal - feat_mean  # Center the signal
        feat_std = np.std(feature_signal)

        # finding all bins with signal larger than std_thresh_factor standard deviations:
        large_signal_bins = np.where(np.abs(feature_signal) > std_thresh_factor * feat_std)[0]
        if len(large_signal_bins) > 0:
            inputFeatures_concat[large_signal_bins,feat] = 0

    print('After removing large magnitude artifacts, inputFeatures_concat shape: ', np.shape(inputFeatures_concat))

    return inputFeatures_concat

def smooth_signal_flat_kernel(inputFeatures, smoothing_window_size):
    # inputFeatures here is a 2D array: n_bins x n_features
    n_features = inputFeatures.shape[1]
    inputFeatures_concat_smooth = []
    for feat in range(n_features): 
        feature_signal = inputFeatures[:,feat]
        feature_signal_smooth = np.convolve(feature_signal, np.ones([1, smoothing_window_size])[0]/smoothing_window_size, mode='same')        
        inputFeatures_concat_smooth.append(feature_signal_smooth)
    
    inputFeatures_concat_smooth = np.transpose(inputFeatures_concat_smooth)
    inputFeatures_concat_smooth = np.array(inputFeatures_concat_smooth)

    return inputFeatures_concat_smooth

def smooth_signal_gaussian_kernel(inputFeatures, window_size):
    # inputFeatures here is a 2D array: n_bins x n_features
    n_features = inputFeatures.shape[1]
    inputFeatures_concat_smooth = []
    
    sigma = window_size / 6  
    kernel_range = np.linspace(-window_size // 2, window_size // 2, window_size)
    gaussian_kernel = np.exp(-0.5 * (kernel_range / sigma) ** 2)
    gaussian_kernel /= np.sum(gaussian_kernel)  # Normalize the kernel

    for feat in range(n_features): 
        feature_signal = inputFeatures[:,feat]
        feature_signal_smooth = np.convolve(feature_signal, gaussian_kernel, mode='same')        
        inputFeatures_concat_smooth.append(feature_signal_smooth)
    
    inputFeatures_concat_smooth = np.transpose(inputFeatures_concat_smooth)
    inputFeatures_concat_smooth = np.array(inputFeatures_concat_smooth)

    return inputFeatures_concat_smooth

def reshape_to_trials(inputFeatures_concat, orig_trial_len):
    inputFeatures_trials = []
    start_bin = 0
    for i in range(len(orig_trial_len)):
        trial_len = orig_trial_len[i]
        end_bin = start_bin + trial_len
        inputFeatures_trials.append(inputFeatures_concat[start_bin:end_bin,:])
        start_bin = end_bin
    return inputFeatures_trials

def remove_buffer(inputFeatures_trials, buffer_bins, min_total_length=0):
    inputFeatures_trials_bufferRemoved = []
    for i in range(len(inputFeatures_trials)):
        trial_data = inputFeatures_trials[i]
        if trial_data.shape[0] > (2*buffer_bins + min_total_length):
            trial_data_bufferRemoved = trial_data[buffer_bins:-buffer_bins,:]
        else:
            trial_data_bufferRemoved = trial_data
            Warning('Trial ', i, ' is shorter than 2*buffer_bins. Not removing any buffer from it.')
            print('Trial ', i, ' is shorter than 2*buffer_bins. Not removing any buffer from it.')
        inputFeatures_trials_bufferRemoved.append(trial_data_bufferRemoved)
    return inputFeatures_trials_bufferRemoved

def cut_trials_relative_to_cue_bin(inputFeatures, cue_bin, bins_before_cue, bins_after_cue):
    cut_features = []
    for features in inputFeatures:
        start_bin = max(0, cue_bin - bins_before_cue)
        end_bin = min(features.shape[0], cue_bin + bins_after_cue)
        cut_features.append(features[start_bin:end_bin, :])
    return cut_features

def cut_inputFeatures_to_min_len(inputFeatures):
    min_len = np.min([len(trial) for trial in inputFeatures])
    print('Cutting all trials to the minimum length of ', min_len, ' bins')
    inputFeatures_cut = [trial[0:min_len,:] for trial in inputFeatures]
    return inputFeatures_cut, min_len

def cut_to_nbins(inputFeatures, n_bins):
    inputFeatures_cut = []
    for tr in range(len(inputFeatures)):
        inputFeatures_cut.append(inputFeatures[tr][:n_bins, :])
        inputFeatures_cut = np.array(inputFeatures_cut)
    return inputFeatures_cut


def preprocess_features(inputFeatures, smoothing_window_size=300, preCueBins=100, min_total_length=0):

    print('Performing cleaning with these parameters : ')
    print('smoothing_window_size: ', smoothing_window_size)
    print('preCueBins: ', preCueBins)
    print('min_total_length: ', min_total_length)
    print('buffer_bins (same as smoothing_window_size): ', smoothing_window_size)
    print('Number of trials before cleaning: ', len(inputFeatures))


    buffer_bins = smoothing_window_size
    n_trials = len(inputFeatures)

    # Remove trials with zero length from inputFeatures and save their indices:
    valid_indices = [i for i in range(n_trials) if inputFeatures[i].shape[0] > 0]
    inputFeatures = [inputFeatures[i] for i in valid_indices]
    print("Number of valid trials: ", len(inputFeatures))

    # Removed indices:
    removed_indices = [i for i in range(n_trials) if i not in valid_indices]
    print(f"Removed {len(removed_indices)} trials with zero length: {removed_indices}")

    # Concatenate all trials:
    inputFeatures_concat, orig_trial_len = concatenate_trials(inputFeatures)
    print('Concatenated inputFeatures shape: ', np.shape(inputFeatures_concat))
    
    # Remove large magnitude artifacts by zeroing noisy bins:
    inputFeatures_concat = remove_magnitude_artifacts(inputFeatures_concat, std_thresh_factor=10)
    
    # Smooth the concatenated features:
    if smoothing_window_size>0:
        inputFeatures_concat_smooth = smooth_signal_gaussian_kernel(inputFeatures_concat, smoothing_window_size)
    else:
        inputFeatures_concat_smooth = inputFeatures_concat
    
    print(np.shape(inputFeatures_concat_smooth))

    # Reshape back to trials:
    inputFeatures = reshape_to_trials(inputFeatures_concat_smooth, orig_trial_len)
    print(np.shape(inputFeatures[1]))

    # Remove buffer from the beginning and end of the concatenated signal, to avoid edge effects from smoothing:
    if buffer_bins > 0:
        inputFeatures = remove_buffer(inputFeatures, buffer_bins, min_total_length)
        print(np.shape(inputFeatures[0]))

    print('After smoothing and buffer removal, number of trials: ', len(inputFeatures))
    print('After smoothing and buffer removal, example trial shape: ', np.shape(inputFeatures[0]))

    # get the lengths of all trials:
    trial_lengths = [inputFeatures[i].shape[0] for i in range(len(inputFeatures))]

    return inputFeatures, valid_indices, trial_lengths



def extract_trials_by_condition(inputFeatures_allTrials_sameSize, stim_cond):
    # All trials are assumed to have the same length here
    condCuesToUse = np.unique(stim_cond)
    print('Conditions in this session: ', condCuesToUse)

    gathered_trials = []
    n_timesteps = np.shape(inputFeatures_allTrials_sameSize[0])[0]
    n_features = inputFeatures_allTrials_sameSize.shape[-1]
    for cond, k in enumerate(condCuesToUse):
        indices = np.where(stim_cond==k)[0]
        all_trials_this_cond = np.zeros((np.shape(indices)[0], n_timesteps, n_features))
        for j, trial_ind in enumerate(indices):        
            all_trials_this_cond[j,:,:] = inputFeatures_allTrials_sameSize[trial_ind][:n_timesteps, :]        
        gathered_trials.append(all_trials_this_cond)
        print(len(gathered_trials[cond]), 'trials found for condition ', k)

    trials_cond_subset = []
    for t in range(len(condCuesToUse)):
        trials_cond_subset.append(gathered_trials[t])
    
    # Finding the minimum number of trials across conditions:
    min_trials = np.min([np.shape(trials_cond_subset[t])[0] for t in range(len(condCuesToUse))])
    print('Minimum number of trials across conditions: ', min_trials)

    # If there are more than min_trials in any condition, select only the first min_trials from that condition:
    for t in range(len(condCuesToUse)):
        if np.shape(trials_cond_subset[t])[0] > min_trials:
            trials_cond_subset[t] = trials_cond_subset[t][:min_trials,:,:]
            print('Condition ', condCuesToUse[t], ' has more than ', min_trials, ' trials. Selecting only the first ', min_trials, ' trials from this condition.')            

    trials_cond_subset = np.array(trials_cond_subset)
    
    return trials_cond_subset # This is ordered by the original ordering 1,2,3,4 = jab, nonW, sentences, words