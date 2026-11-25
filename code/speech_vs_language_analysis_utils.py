# Speech vs. language utils

import numpy as np
from matplotlib.cm import get_cmap
from matplotlib.colors import Normalize

from matplotlib import cm
import scipy.stats

condition_names = ['Jab', 'nonW', 'Sentences', 'Words']
condition_numbers = [1, 2, 3, 4]
condition_index = [0, 1, 2, 3]

# create a dictionary with condition number and index as keys and condition name as value:
conditions_dict = {condition_numbers[i]: condition_names[i] for i in range(len(condition_names))}
conditions_dict_index = {condition_index[i]: condition_names[i] for i in range(len(condition_names))}
conditions_dict2 = {condition_names[i]: condition_numbers[i] for i in range(len(condition_names))}

conditions = ['Sentences', 'Words', 'Jab', 'nonW']

# Set up a colormap and normalize
cmap = get_cmap('viridis')  
norm = Normalize(vmin=0, vmax=len(conditions)*2 - 1)
colors = [cmap(norm(i)) for i in range(len(conditions)*2 )]
colors = colors[0:-1:2 ]


def load_condition_labels(valid_indices):
    stim_cond_path = '../stim/'

    stim_cond_list_allBlocks = []
    n_blocks = 4
    for block in range(n_blocks):
        stim_cond_file = open(f'{stim_cond_path}/block{block}_cond.txt', "r") 
        stim_cond_info = stim_cond_file.read() 
        stim_cond_list = stim_cond_info.split("\n")
        stim_cond_file.close() 
        stim_cond_list_allBlocks.append([int(i) for i in stim_cond_list])

    stim_cond_list_allBlocks = [j for sub in stim_cond_list_allBlocks for j in sub]
    
    print(np.shape(stim_cond_list_allBlocks))
    # Remove labels of trials that were removed:
    stim_cond_list_allBlocks = [stim_cond_list_allBlocks[i] for i in valid_indices]
    print(np.shape(stim_cond_list_allBlocks))

    return stim_cond_list_allBlocks



def concatenate_trials(inputFeatures):
    inputFeatures_concat = np.empty((0, inputFeatures[0].shape[1]))
    orig_trial_len = []
    for i in range(len(inputFeatures)):
        inputFeatures_concat = np.concatenate((inputFeatures_concat, inputFeatures[i]), axis=0)
        orig_trial_len.append(np.shape(inputFeatures[i])[0])
    return inputFeatures_concat, orig_trial_len



def cut_trials_relative_to_cue_bin(inputFeatures, cue_bin, bins_before_cue, bins_after_cue):
    cut_features = []
    for features in inputFeatures:
        start_bin = max(0, cue_bin - bins_before_cue)
        end_bin = min(features.shape[0], cue_bin + bins_after_cue)
        cut_features.append(features[start_bin:end_bin, :])
    return cut_features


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

    trials_cond_subset = np.array(trials_cond_subset)
    
    return trials_cond_subset # This is ordered by the original ordering 1,2,3,4 = jab, nonW, sentences, words



def plot_pca_with_array_contribution(pca_dict, inputFeatures_concat_dict, period, arrays, bins_before_cue, results_dir, n_pcs=None):
    import matplotlib.pyplot as plt
    from matplotlib import cm
    import numpy as np
    from matplotlib.colors import Normalize
    import matplotlib.patches as mpatches
    import matplotlib.lines as mlines
    from matplotlib import gridspec

    time_axis = np.arange(0, np.shape(pca_dict[period]['data_pca_byCondition'])[2]) * 10/1000  # in ms
    
    time_axis = time_axis - bins_before_cue * 10/1000  # align to cue time

    if n_pcs is None:
        n_pcs = pca_dict[period]['pca'].n_components
    
    fig = plt.figure(figsize=(5*n_pcs, 5))
    gs = gridspec.GridSpec(2, n_pcs, height_ratios=[3, 1]) 

    array_contributions = []

    for pc_ind in range(n_pcs):
        ax = fig.add_subplot(gs[0, pc_ind])

        pca_entry = pca_dict[period]
        data_pca_byCondition = pca_entry['data_pca_byCondition']

        print(np.shape(data_pca_byCondition))
        
        mean_per_condition = np.mean(data_pca_byCondition[:, :, :, pc_ind], axis=1)  # Average over trials within each condition
        std_per_condition = np.std(data_pca_byCondition[:, :, :, pc_ind], axis=1) 
        sem_per_condition = np.std(data_pca_byCondition[:, :, :, pc_ind], axis=1) / np.sqrt(data_pca_byCondition.shape[1])
        
        # Plot each condition   
        for i, cond in enumerate(conditions):
            cond_ind = conditions_dict2[cond] - 1  # condition indices start from 0
            ax.plot(time_axis, mean_per_condition[cond_ind], color=colors[i], label=cond)

            ax.fill_between(time_axis,
                            mean_per_condition[cond_ind] - sem_per_condition[cond_ind],
                            mean_per_condition[cond_ind] + sem_per_condition[cond_ind],
                            color=colors[i], alpha=0.3)
        pc_fev = pca_dict[period]['pca'].explained_variance_ratio_[pc_ind] * 100
        ax.set_title(f'PC {pc_ind + 1}: FEV = {pc_fev:.2f} %', fontsize=22)
        ax.set_xlabel('Time (bins)', fontsize = 18)
        ax.set_ylabel('PC Amplitude', fontsize = 18)

        if pc_ind == n_pcs - 1:
                # put the legend to the right of the plot:
                ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=20)
                               
        if period == 'trialStart':
            ax.axvline(x=0, color='r', linestyle='--')
            ax.axvline(x=7, color='g', linestyle='--')
        
        # Adjust font sizes 
        ax.tick_params(axis='both', which='major', labelsize=20)


        # Pie chart of array contributions
        ax_pie = fig.add_subplot(gs[1, pc_ind])
        pc_components = pca_dict[period]['pca'].components_[pc_ind] 
        
        # Calculating contribution per array
        pc_array_contributions = []
        start_idx = 0
        n_features = np.shape(inputFeatures_concat_dict[period])[1]
        print('n_features', n_features)
        for array in arrays:
            n_channels = int(n_features/len(arrays))
            end_idx = start_idx + n_channels
            contribution = np.sum(pc_components[start_idx:end_idx]**2)
            pc_array_contributions.append(contribution)
            start_idx = end_idx
        pc_array_contributions = np.array(pc_array_contributions)
        if len(arrays)>2 and arrays[2]=='55b':
            pc_array_contributions = pc_array_contributions[[0,2,1,3]]
        pc_array_contributions = pc_array_contributions / np.sum(pc_array_contributions)
        array_contributions.append(pc_array_contributions)
        ax_pie.pie(pc_array_contributions, autopct='%1.1f%%', startangle=140, textprops={'size': 18}, pctdistance=1.3)
    ax_pie.legend(arrays, loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=20)
    if len(arrays)>2 and arrays[2]=='55b':
        ax_pie.legend(handles=[mpatches.Patch(color='C0', label=arrays[0]),
                               mpatches.Patch(color='C1', label=arrays[2]),
                               mpatches.Patch(color='C2', label=arrays[1]),
                               mpatches.Patch(color='C3', label=arrays[3])],
                               loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=20)


    plt.tight_layout()
    plt.savefig(results_dir + f'PCA_{period}_timecourses_and_array_contributions.png')
    plt.savefig(results_dir + f'PCA_{period}_timecourses_and_array_contributions.svg')

    return fig, array_contributions


def calc_TuningFVAF(dat, window):

    mapping = conditions
    nFeat = dat[0].shape[2]
    nClasses = len(mapping)
    sets = [list(range(len(mapping)))]
    nTrials = 0
    for cue in dat:
        nTrials +=  cue.shape[0]
        
    trialVectors = np.zeros([nTrials, nFeat])
    predVectors = np.zeros([nTrials, nFeat])
    trial_cues = []
    tuningR2 = np.zeros([nFeat, 1])
    tuningPVal = np.zeros([nFeat, 1])
    
    t = 0
    for cue_ind, cue in enumerate(dat):
        for trial in cue:
            trialVectors[t,:] = np.mean(trial[window[0]:window[1],:], axis=0)
            t+=1
            trial_cues.append(cue_ind)
    trial_cues = np.array(trial_cues)

    random_order = np.random.choice(np.arange(trial_cues.shape[0]), trial_cues.shape[0], replace=False)
    trial_cues = trial_cues[random_order]
    trialVectors = trialVectors[random_order, :]
    #split observations into folds
    nFolds = 10
    heldOutIdx = []
    minPerFold = np.floor(nTrials/nFolds).astype(np.int32)
    remainder = nTrials-minPerFold*nFolds
    if remainder>0:
        currIdx = np.arange(0,(minPerFold)).astype(np.int32)
    else:
        currIdx = np.arange(0,minPerFold).astype(np.int32)

    for x in range(nFolds):
        heldOutIdx.append(currIdx.copy())
        currIdx += len(currIdx)
        if remainder!=0 and x==remainder:
            currIdx = currIdx[0:-1]
    
    for foldIdx in range(nFolds):
        meanVectors = np.zeros([nClasses, nFeat])
        for m in range(nClasses):
            trlIdx = np.squeeze(np.argwhere(trial_cues==m))
            
            trlIdx = np.setdiff1d(trlIdx, heldOutIdx[foldIdx])
            meanVectors[m,:] = np.mean(trialVectors[trlIdx,:], axis=0)

        for t in heldOutIdx[foldIdx]:
            predVectors[t,:] = meanVectors[trial_cues[t],:]

   
    for setIdx in range(len(sets)):
        mSet = sets[setIdx]
        trlIdx = np.argwhere(np.in1d(trial_cues, mSet))
        SSTOT = np.sum(np.square(trialVectors[trlIdx,:]-np.mean(trialVectors[trlIdx,:],axis=0,keepdims=True)), axis=0)
        SSERR = np.sum(np.square(trialVectors[trlIdx,:]-predVectors[trlIdx,:]), axis=0)


        print('SSTOT, SSERR')
        print(SSTOT, SSERR)

        tuningR2[:,setIdx] = 1-SSERR/SSTOT
        
        groupVectors = []
        for m in mSet:
            trlIdx = np.argwhere(trial_cues==m)
            groupVectors.append(trialVectors[trlIdx,:])
            
        fResults = scipy.stats.f_oneway(*groupVectors,axis=0)
        tuningPVal[:,setIdx] = fResults[1]

    return tuningR2, tuningPVal


def plot_3d_pca_trajectories(pca_dict_trials_same_size, pcs_list, results_dir):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib import cm
    import numpy as np
    from matplotlib.colors import Normalize

    plt.rcParams.update({
        'font.size': 16,  
        'axes.titlesize': 18,  
        'axes.labelsize': 18,  
        'xtick.labelsize': 18,  
        'ytick.labelsize': 18   
    })

    periods = pca_dict_trials_same_size.keys()
    n_periods = len(periods)
    n_pcs = np.shape(pca_dict_trials_same_size[list(periods)[0]]['data_pca'])[1]
    print('Total number of PCs: ', n_pcs)
    pc1_ind = pcs_list[0]
    pc2_ind = pcs_list[1]
    pc3_ind = pcs_list[2]

    # Set up a colormap and normalize
    cmap = get_cmap('viridis') 
    norm = Normalize(vmin=0, vmax=len(conditions)*2 - 1)
    colors = [cmap(norm(i)) for i in range(len(conditions)*2 )]
    colors = colors[0:-1:2 ]

    fig_all = {}
    for period_ind, period in enumerate(periods):
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        pca_entry = pca_dict_trials_same_size[period]
        data_pca_byCondition = pca_entry['data_pca_byCondition']

        mean_per_condition = np.mean(data_pca_byCondition,axis=1) 
        
        max_trial_length = np.shape(data_pca_byCondition)[2]

        start_bin = 30
        for i,cond in enumerate(conditions):
            cond_ind = conditions_dict2[cond]-1
            mean_data = mean_per_condition[cond_ind,:,:]
            time_axis = np.arange(max_trial_length) * 10
            ax.plot(mean_data[start_bin:, pc1_ind], mean_data[start_bin:, pc2_ind], mean_data[start_bin:, pc3_ind], label=cond, color=colors[i], linewidth=4)

            for t in range(start_bin, max_trial_length, max_trial_length // 5):
                if t + 1 < max_trial_length:
                    ax.quiver(mean_data[t, pc1_ind], mean_data[t, pc2_ind], mean_data[t, pc3_ind],
                              mean_data[t + 1, pc1_ind] - mean_data[t, pc1_ind],
                              mean_data[t + 1, pc2_ind] - mean_data[t, pc2_ind],
                              mean_data[t + 1, pc3_ind] - mean_data[t, pc3_ind],
                              color=colors[cond_ind], arrow_length_ratio=0.1)

            ax.scatter(mean_data[50, pc1_ind], mean_data[50, pc2_ind], mean_data[50, pc3_ind], color='r', s=100, marker='o')
            if period=='trialStart':
                ax.scatter(mean_data[750, pc1_ind], mean_data[750, pc2_ind], mean_data[750, pc3_ind], color='g', s=100, marker='o')
        ax.set_title(f'3D PCA Trajectories - {period} aligned')
        ax.set_xlabel('PC ' + str(pc1_ind+1))
        ax.set_ylabel('PC ' + str(pc2_ind+1))
        ax.set_zlabel('PC ' + str(pc3_ind+1))
        ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1))
        plt.tight_layout()

        plt.savefig(results_dir + f'pca_3d_trajectories_{period}.png', bbox_inches='tight')
        plt.savefig(results_dir + f'pca_3d_trajectories_{period}.svg', bbox_inches='tight')

        fig_all[period] = fig

    return fig_all



def boxplot_curvature_by_condition_with_significance(pca_dict_trials_same_size, period, pcs, preCueBins, bin_range, bin_compression_factor, results_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import ttest_ind
    from matplotlib.colors import Normalize
    from matplotlib.cm import get_cmap

    pca_entry = pca_dict_trials_same_size[period]
    data_pca_conds = pca_entry['data_pca_byCondition']
    condition_labels = ['Jab', 'nonW', 'Sentences', 'Words']
    n_conditions = len(conditions)

    curvature_per_condition = {cond: [] for cond in conditions}

    gradient_step = 1

    dt = bin_compression_factor*10/1000  

    start_bin = preCueBins + bin_range[0]
    end_bin = preCueBins + bin_range[1]

    for i,cond in enumerate(conditions):
        cond_ind = condition_labels.index(cond)
        cond_name = conditions_dict[cond_ind+1]
        data_pca_trials = data_pca_conds[cond_ind]
        for trial_ind, trial_data in enumerate(data_pca_trials):
            
            pc_data = trial_data[start_bin:end_bin:gradient_step, pcs]  

            tangents = np.gradient(pc_data, dt, axis=0)
            tangents_norm = np.linalg.norm(tangents, axis=1, keepdims=True)
            tangents_unit = tangents / (tangents_norm + 1e-10)  # Avoid division by zero
            dT_ds = np.gradient(tangents_unit, dt, axis=0)
            curvature = np.linalg.norm(dT_ds, axis=1)

            avg_curvature = np.mean(curvature)
            curvature_per_condition[cond_name].append(avg_curvature)

    data_to_plot = [curvature_per_condition[cond] for cond in conditions]
    print(np.shape(data_to_plot))


    fig, ax = plt.subplots(figsize=(5, 5))
    boxprops = dict(linestyle='-', linewidth=2, color='k')
    medianprops = dict(linestyle='-', linewidth=2.5, color='firebrick')
    bp = ax.boxplot(data_to_plot, patch_artist=True, boxprops=boxprops, medianprops=medianprops)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax.set_xticklabels(conditions, fontsize=20, rotation=45)

    ax.set_ylabel('Average Curvature', fontsize=20)
    ax.set_title(f'Trajectory Curvature by Condition - {period} aligned', fontsize=20)

    ax.set_ylim([0, 5])    
    ax.set_yticklabels(ax.get_yticks(), fontsize=20)


    # Add significance stars
    y_max = max([max(data) if data else 0 for data in data_to_plot])
    y_min = min([min(data) if data else 0 for data in data_to_plot])
    y_range = y_max - y_min
    star_y = y_max + 0.1 * y_range
    star_height = 0.04 * y_range

    for i in range(n_conditions):
        for j in range(i + 1, n_conditions):
            if data_to_plot[i] and data_to_plot[j]:  
                stat, p_value = ttest_ind(data_to_plot[i], data_to_plot[j])
                if p_value < 0.05:
                    print(p_value)
                    ax.plot([i + 1, j + 1], [star_y, star_y], color='k')
                    ax.text((i + j + 2) / 2, star_y + star_height / 2, '*', ha='center', va='bottom', color='k', fontsize=20)
                    star_y += star_height

    plt.tight_layout()
    plt.savefig(results_dir + f'boxplot_trajectory_curvature_{period}_with_significance.png', bbox_inches='tight')
    plt.savefig(results_dir + f'boxplot_trajectory_curvature_{period}_with_significance.svg', bbox_inches='tight')

    return data_to_plot



def plot_curvature_timecourse(pca_dict_trials_same_size, period, pcs, preCueBins, bin_range, bin_compression_factor, results_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import ttest_ind
    from matplotlib.colors import Normalize
    from matplotlib.cm import get_cmap
    from preprocess_features import smooth_signal_gaussian_kernel

    pca_entry = pca_dict_trials_same_size[period]
    data_pca_conds = pca_entry['data_pca_byCondition']

    times = np.arange(0,np.shape(data_pca_conds)[2])
    times = ( times - preCueBins ) *bin_compression_factor*10/1000
    dt = bin_compression_factor*10/1000  

    smoothing_constant = 2
    
    gradient_step = 1


    start_bin = preCueBins + bin_range[0]
    end_bin = preCueBins + bin_range[1]

    times = times[start_bin:end_bin:gradient_step]

    curvature_timecourse_allConds = []

    for i,cond in enumerate(conditions):
        cond_ind = conditions_dict2[cond] - 1         
        data_pca_trials = data_pca_conds[cond_ind]
        curvature_timecourse = []
        for trial_ind, trial_data in enumerate(data_pca_trials):

            pc_data = trial_data[start_bin:end_bin:gradient_step, pcs]  
            
            tangents = np.gradient(pc_data, dt, axis=0)
            tangents_norm = np.linalg.norm(tangents, axis=1, keepdims=True)
            tangents_unit = tangents / (tangents_norm + 1e-10)  # Avoid division by zero
            dtangents_dt = np.gradient(tangents_unit, dt, axis=0)
            curvature = np.linalg.norm(dtangents_dt, axis=1)             

            curvature_timecourse.append(curvature) 
        
        curvature_timecourse = np.array(curvature_timecourse)
        # Performing smoothing:
        # The transpose is needed becuse this smoothing function expects [timepoints, features].
        curvature_timecourse_smooth = smooth_signal_gaussian_kernel(curvature_timecourse.T, smoothing_constant).T

        curvature_timecourse_allConds.append(curvature_timecourse_smooth) # [cond, trial, timepoints]

    fig, ax = plt.subplots(figsize=(6, 4))    

    curvature_timecourse_mean = np.mean(curvature_timecourse_allConds, axis=1)
    n_trials = np.shape(curvature_timecourse_allConds)[1]

    sem = np.std(curvature_timecourse_allConds, axis=1, ddof=1) / np.sqrt(n_trials)  

    
    for i,cond in enumerate(conditions):
        ax.plot(times[0:len(curvature_timecourse_mean[i,:])], curvature_timecourse_mean[i,:], color=colors[i], label=cond,linewidth=3)
        ax.fill_between(times[0:len(curvature_timecourse_mean[i,:])], curvature_timecourse_mean[i,:] - sem[i,:], curvature_timecourse_mean[i,:] + sem[i,:], color=colors[i], alpha=0.3)

    ax.set_xticklabels(ax.get_xticks(), fontsize=20)
    ax.set_yticklabels(ax.get_yticks(), fontsize=20)
    ax.legend(bbox_to_anchor=(1.5, 1.0))

    ax.set_title(f'Curvature vs. time, aligned to {period}')

    ax.axvline(x=0, color='black', linestyle='--', linewidth=1)

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Curvature')

    plt.savefig(results_dir + f'trajectory_curvature_timecourse_{period}_with_significance.png', bbox_inches='tight')
    plt.savefig(results_dir + f'trajectory_curvature_timecourse_{period}_with_significance.svg', bbox_inches='tight')


def plot_pca_time_averaged_trials(pca_dict, period, pc1, pc2, results_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize
    from matplotlib.cm import get_cmap

    plt.figure(figsize=(8, 6))
    data_pca_byCondition = pca_dict[period]['data_pca_byCondition']
    data_pca_byCondition = np.asarray(data_pca_byCondition)

    data_pca_byCondition_timeAveraged = np.mean(data_pca_byCondition, axis=2)

    n_trials = np.shape(data_pca_byCondition_timeAveraged)[1]
   
    for i, cond in enumerate(conditions):
        cond_ind = conditions_dict2[cond] - 1
        x = data_pca_byCondition_timeAveraged[cond_ind, :, pc1]
        y = data_pca_byCondition_timeAveraged[cond_ind, :, pc2]

        plt.scatter(x, y, color=colors[i], label=cond, alpha=0.7)
    
    plt.xlabel(f'PC {pc1 + 1}')
    plt.ylabel(f'PC {pc2 + 1}')
    plt.title(f'PCA Time-Averaged Trials - {period} aligned')
    plt.legend(bbox_to_anchor=(1.05, 1))
    plt.tight_layout()

    plt.savefig(results_dir + f'PCA_time_averaged_trials_{period}_PC{pc1+1}_PC{pc2+1}.png')
    plt.savefig(results_dir + f'PCA_time_averaged_trials_{period}_PC{pc1+1}_PC{pc2+1}.svg')

       
def plot_pca_time_averaged_trials_3d(pca_dict, period, pc1, pc2, pc3, results_dir):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np
    from matplotlib.colors import Normalize
    from matplotlib.cm import get_cmap

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    data_pca_byCondition = pca_dict[period]['data_pca_byCondition']
    data_pca_byCondition = np.asarray(data_pca_byCondition)

    data_pca_byCondition_timeAveraged = np.mean(data_pca_byCondition, axis=2)

    n_trials = np.shape(data_pca_byCondition_timeAveraged)[1]
   
    for i, cond in enumerate(conditions):
        cond_ind = conditions_dict2[cond] - 1
        x = data_pca_byCondition_timeAveraged[cond_ind, :, pc1]
        y = data_pca_byCondition_timeAveraged[cond_ind, :, pc2]
        z = data_pca_byCondition_timeAveraged[cond_ind, :, pc3]

        ax.scatter(x, y, z, color=colors[i], label=cond, alpha=0.7)
    
    ax.set_xlabel(f'PC {pc1 + 1}')
    ax.set_ylabel(f'PC {pc2 + 1}')
    ax.set_zlabel(f'PC {pc3 + 1}')
    ax.set_title(f'PCA Time-Averaged Trials - {period} aligned')
    ax.legend(bbox_to_anchor=(1.05, 1))
    plt.tight_layout()

    plt.savefig(results_dir + f'PCA_time_averaged_trials_3D_{period}_PC{pc1+1}_PC{pc2+1}_PC{pc3+1}.png')
    plt.savefig(results_dir + f'PCA_time_averaged_trials_3D_{period}_PC{pc1+1}_PC{pc2+1}_PC{pc3+1}.svg')



# Maarten's fix for dPCA:
def transform_fix(dpca_model, X, marginalization=None):
    """Apply the dimensionality reduction on X.
    X is projected on the first principal components previous extracted
    from a training set.
    
    Parameters
    ----------
    X: array-like, shape (n_samples, n_features_1, n_features_2, ...)
        Training data, where n_samples in the number of samples
        and n_features_j is the number of the j-features (where the axis correspond
        to different parameters).
    marginalization : str or None
        Marginalization subspace upon which to project, if None return dict
        with projections on all marginalizations
    
    Returns
    -------
    X_new : dict with arrays of the same shape as X
        Dictionary in which each key refers to one marginalization and the value is the
        latent component. If specific marginalization is given, returns only array
    """

    X_shape = X.shape

    X = dpca_model._zero_mean(X)
    X_flat = X.reshape((X.shape[0], -1))
    total_variance = np.sum(X_flat**2)

    X_transformed = {}
    dpca_model.explained_variance_ratio_ = {}

    evs_total = 0
    for marginal in list(dpca_model.marginalizations.keys()):
        print(marginal)

        D = dpca_model.D[marginal]  # Decoder
        F = dpca_model.P[marginal]  # Encoder \\ Not sure why F is called P here
        Z = D.T @ X_flat      # NOTE: @ is functionally equivalent with np.dot only in 2D arrays.
        X_transformed[marginal] = Z.reshape(dpca_model.n_components, *X_shape[1:])

        # Calculate explained variance per component
        evs = []
        for i in np.arange(dpca_model.n_components):
            Z_k = D[:, [i]].T @ X_flat  # Columns indexed as list so that it remains an 2D matrix of size [n x 1]
            X_recon_k = F[:, [i]] @ Z_k
            evs += [1 - np.sum((X_flat - X_recon_k)**2) / total_variance]
            print(evs[-1])
        
        dpca_model.explained_variance_ratio_[marginal] = evs
        print(evs)
        print(f'Total explained variance for {marginal}: {np.sum(evs)}')

        evs_total = evs_total + np.sum(evs)

        # Sanity check
        X_reconstructed =  F @ D.T @ X_flat
        explained_variance = 1 - np.sum((X_flat - X_reconstructed)**2) / total_variance
        assert (np.sum(evs) - explained_variance) < 1e-6, f'difference between sum(evs) and overal ev for {marginal} is larger than 1e-6'
    
    print(f'Total explained variance (all marginals): {evs_total}')
    
    if marginalization is not None:
        if marginalization not in X_transformed:
            raise KeyError(f'{marginalization} not in {list(X_transformed.keys())}')
        dpca_model.explained_variance_ratio_ = {marginalization: dpca_model.explained_variance_ratio_[marginalization]}
        return X_transformed[marginalization]
    
    return X_transformed



# Separating the explained variance to chunks of chunk_size (e.g.128) channels
def compute_dpca_explained_variance_per_channel_chunk(dpca_model, X, chunk_size, n_components=None):
    """Compute explained variance per channel chunk.
    
    Parameters
    ----------
    dpca_model : dPCA model
        Trained dPCA model.
    X: array-like, shape (n_features, n_conditions, n_timepoints)
        Data to compute explained variance on.
    chunk_size : int
        Size of each channel chunk.
    
    Returns
    -------
    explained_variance_chunks : dict
        Dictionary with explained variance per chunk for each marginalization.
    """
    X_shape = X.shape
    X = dpca_model._zero_mean(X)
    X_flat = X.reshape((X.shape[0], -1))

    if n_components is None:
        n_components=dpca_model.n_components

    explained_variance_chunks = {}

    n_channels = X_shape[0]
    n_chunks = n_channels // chunk_size

    # calculating total variance per chunk:
    total_variance_chunks = np.zeros(n_chunks)
    for chunk_idx in range(n_chunks):
        channel_indices = np.arange(chunk_idx * chunk_size, (chunk_idx + 1) * chunk_size)
        X_chunk = X_flat[channel_indices, :]
        total_variance_chunk = np.sum(X_chunk**2)
        total_variance_chunks[chunk_idx] = total_variance_chunk

    for marginal in list(dpca_model.marginalizations.keys()):
        D = dpca_model.D[marginal]  
        F = dpca_model.P[marginal]  

        evs_chunks = np.zeros(n_chunks)

        for chunk_idx in range(n_chunks):
            channel_indices = np.arange(chunk_idx * chunk_size, (chunk_idx + 1) * chunk_size)
            D_chunk = D[channel_indices, :n_components]
            F_chunk = F[channel_indices, :n_components]

            Z_chunk = D_chunk.T @ X_flat[channel_indices, :]
            X_reconstructed_chunk = F_chunk @ Z_chunk

            evs_chunk = 1 - np.sum((X_flat[channel_indices, :] - X_reconstructed_chunk)**2) / total_variance_chunks[chunk_idx]
            evs_chunks[chunk_idx] = evs_chunk

        explained_variance_chunks[marginal] = evs_chunks

    return explained_variance_chunks



# same as compute_dpca_explained_variance_per_channel_chunk but also calculating the variance per channel chunk separately for each component:
def compute_dpca_explained_variance_per_channel_chunk_per_component(dpca_model, X, chunk_size, n_components=None):
    """Compute explained variance per channel chunk and per component.
    
    Parameters
    ----------
    dpca_model : dPCA model
        Trained dPCA model.
    X: array-like, shape (n_features, n_conditions, n_timepoints)
        Data to compute explained variance on.
    chunk_size : int
        Size of each channel chunk.
    
    Returns
    -------
    explained_variance_chunks_components : dict
        Dictionary with explained variance per chunk and per component for each marginalization.
    """
    X_shape = X.shape
    X = dpca_model._zero_mean(X)
    X_flat = X.reshape((X.shape[0], -1))

    explained_variance_chunks_components = {}

    n_channels = X_shape[0]
    n_chunks = n_channels // chunk_size

    for marginal in list(dpca_model.marginalizations.keys()):
        D = dpca_model.D[marginal]  
        F = dpca_model.P[marginal]  

        if n_components is None:
            n_components = D.shape[1]
        evs_chunks_components = np.zeros((n_chunks, n_components))

        for chunk_idx in range(n_chunks):
            channel_indices = np.arange(chunk_idx * chunk_size, (chunk_idx + 1) * chunk_size)
            D_chunk = D[channel_indices, :]
            F_chunk = F[channel_indices, :]

            for comp_idx in range(n_components):
                Z_chunk = D_chunk[:, [comp_idx]].T @ X_flat[channel_indices, :]
                X_reconstructed_chunk = F_chunk[:, [comp_idx]] @ Z_chunk

                total_variance_chunk = np.sum(X_flat[channel_indices, :]**2)
                evs_chunk_comp = 1 - np.sum((X_flat[channel_indices, :] - X_reconstructed_chunk)**2) / total_variance_chunk
                evs_chunks_components[chunk_idx, comp_idx] = evs_chunk_comp

        explained_variance_chunks_components[marginal] = evs_chunks_components

    return explained_variance_chunks_components


def plot_explained_variance_all(explained_variance_all, explained_variance_per_area, areas, results_dir, n_components=None):
    import matplotlib.pyplot as plt
    import numpy as np
    n_areas = len(areas)
    marginalizations = list(explained_variance_all.keys())
    bar_width = 0.2
    fig, ax = plt.subplots(figsize=(10, 6))
    indices = np.arange(n_areas + 1)  # +1 for the all channels bar
    bottom = np.zeros(n_areas + 1)
    colors = ['lightsalmon', 'skyblue', 'palegreen']

    
    # Plot all channels
    bottom[-1] = 0
    for i, marginal in enumerate(marginalizations):
        if n_components is None:
            n_components = len(explained_variance_all[marginal]) 
        print(n_components)
        evs_all = np.sum(explained_variance_all[marginal][0:n_components])
        ax.bar(indices[0], evs_all, bar_width, bottom=bottom[-1], label="", color=colors[i])
        bottom[-1] += evs_all

    # Plot per area
    for i, marginal in enumerate(marginalizations):
        evs_area = explained_variance_per_area[marginal]
        ax.bar(indices[1:], evs_area, bar_width, bottom=bottom[:-1], label=marginal, color=colors[i])
        bottom[:-1] += evs_area
    

    ax.set_xticks(indices)
    ax.set_xticklabels(['All Channels'] + areas)
    ax.set_ylabel('Explained Variance')
    ax.set_title('Explained Variance per Area and All Channels')
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1))
    plt.tight_layout()
    plt.savefig(f"{results_dir}/explained_variance_all.svg")
    plt.show()
