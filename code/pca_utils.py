# For a given period, plot the trial averaged PCA timecourse for each condition, for the first 10 PCs as in plot_pca_components_by_condition, and underneath each plot the relative contribution of each array to that PC as a pie chart:

from matplotlib.cm import get_cmap

import numpy as np

from sklearn.decomposition import PCA


def extract_pca_components(inputFeatures_concat, n_components):
    pca = PCA(n_components=n_components)
    pca.fit(inputFeatures_concat)
    inputFeatures_pca = pca.transform(inputFeatures_concat)
    print('Explained variance ratio of the top', n_components, 'PCA components: ', pca.explained_variance_ratio_)
    print('Total explained variance by the top', n_components, 'PCA components: ', np.sum(pca.explained_variance_ratio_))
    return pca, inputFeatures_pca


def plot_pca_with_array_contribution(pca_dict, inputFeatures_concat_dict, arrays, conditions_dict, conditions, results_dir, n_pcs=None):
    import matplotlib.pyplot as plt
    from matplotlib import cm
    import numpy as np
    from matplotlib.colors import Normalize
    import matplotlib.patches as mpatches
    import matplotlib.lines as mlines
    from matplotlib import gridspec

    plt.rcParams.update({
        'font.size': 16,  
        'axes.titlesize': 18,  
        'axes.labelsize': 16,  
        'xtick.labelsize': 14,  
        'ytick.labelsize': 14   
    })

    periods = pca_dict.keys()
    n_periods = len(periods)

    if n_pcs is None:
        n_pcs = pca_dict[list(periods)[0]]['pca'].n_components

    cmap = get_cmap('viridis')  
    norm = Normalize(vmin=0, vmax=len(conditions)*2 - 1)
    colors = [cmap(norm(i)) for i in range(len(conditions)*2 )]
    colors = colors[0:-1:2 ]

    for period_ind, period in enumerate(periods):
        fig = plt.figure(figsize=(5*n_pcs, 8))
        gs = gridspec.GridSpec(2, n_pcs, height_ratios=[3, 1]) 

        for pc_ind in range(n_pcs):
            ax = fig.add_subplot(gs[0, pc_ind])

            pca_entry = pca_dict[period]
            data_pca_trials = pca_entry['data_pca_trials']
            condition_labels = pca_entry['condition_labels']
            trial_lengths = [trial.shape[0] for trial in data_pca_trials]
            max_trial_length = np.max(trial_lengths)

            mean_per_condition = {cond: np.zeros((max_trial_length,)) for cond in conditions}
            sem_per_condition = {cond: np.zeros((max_trial_length,)) for cond in conditions}
            counts_per_condition = {cond: np.zeros((max_trial_length,)) for cond in conditions}

            for trial_ind, trial_data in enumerate(data_pca_trials):
                cond_num = condition_labels[trial_ind]
                cond_name = conditions_dict[cond_num]
                trial_length = trial_data.shape[0]
                pc_data = trial_data[:, pc_ind]

                mean_per_condition[cond_name][:trial_length] += pc_data
                sem_per_condition[cond_name][:trial_length] += pc_data**2
                counts_per_condition[cond_name][:trial_length] += 1

            for cond in conditions:
                valid_counts = counts_per_condition[cond] > 0
                mean_per_condition[cond][valid_counts] /= counts_per_condition[cond][valid_counts]
                sem_per_condition[cond][valid_counts] = np.sqrt(sem_per_condition[cond][valid_counts] 
                                                                / counts_per_condition[cond][valid_counts] 
                                                                - mean_per_condition[cond][valid_counts]**2) / np.sqrt(counts_per_condition[cond][valid_counts])
            for cond_ind, cond in enumerate(conditions):
                mean_data = mean_per_condition[cond]
                sem_data = sem_per_condition[cond]
                
                time_axis = np.arange(max_trial_length) * 10
                ax.plot(time_axis, mean_data, label=cond, color=colors[cond_ind], linewidth=4)
                ax.fill_between(time_axis, mean_data - sem_data, mean_data + sem_data, color=colors[cond_ind], alpha=0.3)
            ax.set_title(f' PC {pc_ind+1}')
            ax.set_xlabel('Time (ms)')
            if pc_ind == n_pcs - 1:

                ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1))
            if period == 'trialStart':
                ax.axvline(x=500, color='r', linestyle='--')
                ax.axvline(x=7000, color='g', linestyle='--')
            else:
                ax.axvline(x=500, color='r', linestyle='--')            
            ax.set_xlim([0, max_trial_length*10])

            ax_pie = fig.add_subplot(gs[1, pc_ind])
            inputFeatures_concat = inputFeatures_concat_dict[period]
            pca = pca_entry['pca']
            n_arrays = len(arrays)
            n_features = inputFeatures_concat.shape[1]
            features_per_array = n_features // n_arrays
            contribution_per_array = []
            for array_ind in range(n_arrays):
                start_feat = array_ind * features_per_array
                end_feat = (array_ind + 1) * features_per_array
                array_components = pca.components_[:, start_feat:end_feat]
                array_contribution = np.sum(array_components**2, axis=1)
                contribution_per_array.append(array_contribution)
            contribution_per_array = np.array(contribution_per_array).T
            contribution_per_array_normalized = contribution_per_array / np.sum(contribution_per_array, axis=1, keepdims=True)
            contribution_per_array_normalized = np.transpose(contribution_per_array_normalized)
            data_to_plot = np.asarray(contribution_per_array_normalized)[:,pc_ind]
            colors_pie = cm.coolwarm([0, 0.1, 1, 1-0.1])
            ax_pie.pie(data_to_plot, colors=colors_pie, startangle=90)
            if pc_ind == n_pcs - 1:
                lines = [mlines.Line2D([], [], color=colors_pie[i], marker='o', linestyle='None', markersize=10, label=arrays[i]) for i in range(len(arrays))]
                ax_pie.legend(handles=lines, loc='upper left', bbox_to_anchor=(1.05, 1))
            ax_pie.set_title('Array Contribution')
        plt.suptitle(f'{period} aligned')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        # plt.show()

