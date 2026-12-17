% plot_paper_figures.m
% Loads precomputed results and generates paper-ready figures.
% Run run_undersampling_experiment.m first to generate figures/results.mat.

this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir), this_dir = pwd; end

fig_dir  = fullfile(this_dir, 'figures');
mat_file = fullfile(fig_dir, 'results.mat');
if ~exist(mat_file, 'file')
    error('results.mat not found. Run run_undersampling_experiment.m first.');
end
load(mat_file);

% -------------------------------------------------------------------------
% Layout constants for single-column figures
% -------------------------------------------------------------------------
col_width_in = 3.5;   % single column width (inches)
row_height_in = 2.8;  % height per row of subplots
font_size     = 8;
line_width    = 1.2;
marker_size   = 5;

mask_colors = {[0.2 0.2 0.8], [0.8 0.2 0.2], [0.1 0.75 0.1], [0.9 0.5 0.0]};

n_ds    = numel(datasets);
n_R     = numel(accel_values);
n_cf    = numel(center_fracs);
n_masks = numel(mask_names);

% Helper: median over finite seed values for a (n_seeds,) vector
med = @(v) median(v(isfinite(v)));

% -------------------------------------------------------------------------
% Figure: NMSE vs R, all 4 masks, all center_fracs
%         Top row = knee, bottom row = brain, columns = center_frac values.
% -------------------------------------------------------------------------
fig = figure('Units', 'inches', 'Position', [1 1 col_width_in*3+0.8 row_height_in*2+0.6]);

for di = 1:n_ds
    for ci = 1:n_cf
        subplot(n_ds, n_cf, (di-1)*n_cf + ci); hold on;

        for mi = 1:n_masks
            mu = nan(n_R, 1);
            for ri = 1:n_R
                v = squeeze(nmse_cs(di, ci, ri, mi, :));
                if any(isfinite(v)), mu(ri) = med(v); end
            end
            plot(accel_values, mu, '-o', ...
                'Color',           mask_colors{mi}, ...
                'LineWidth',       line_width, ...
                'MarkerSize',      marker_size, ...
                'MarkerFaceColor', mask_colors{mi}, ...
                'DisplayName',     mask_names{mi});
        end

        xlabel('Acceleration factor R', 'FontSize', font_size);
        ylabel('NMSE',                  'FontSize', font_size);
        title(sprintf('%s  —  cf = %.2f', upper(datasets{di}), center_fracs(ci)), ...
            'FontSize', font_size, 'FontWeight', 'bold');
        set(gca, 'FontSize', font_size);
        grid on; box on;

        % Legend only on the top-right subplot
        if di == 1 && ci == n_cf
            legend('Location', 'southeast', 'FontSize', font_size - 1);
        end
    end
end


out = fullfile(fig_dir, 'paper_fig_nmse_vs_R_all.pdf');
exportgraphics(fig, out, 'ContentType', 'vector');
fprintf('Saved %s\n', out);
