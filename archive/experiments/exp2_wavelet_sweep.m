%% Experiment 2: Wavelet threshold sweep

experiment_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(experiment_dir), 'src'));

% Match Exp 1's random-mask setup.
file_idx = 1;
slice_idx = [];        % Middle slice
crop_size = 320;
accel = 4;
center_frac = 0.08;
seed = 0;
nIter = 200;
lambda_values = [0, 0.0001, 0.0003, 0.001, 0.003];

k_raw = double(load_mri_data(file_idx, slice_idx));
[img, k_full] = prep_slice(k_raw.', crop_size);
[zf, y, mask, info] = zero_filled_baseline(k_full, accel, center_frac, seed);
fprintf('Requested R = %g, realized R = %.2f (%d columns)\n', ...
    accel, info.actual_accel, info.num_sampled_cols);

ref = abs(img);
peak = max(ref(:));
reference_energy = sum(ref(:).^2);

% The first entry is the baseline. Every other entry uses the same y and mask.
labels = ["Zero-fill"; compose("Haar (%g)", lambda_values(:))];
lambda_column = [NaN; lambda_values(:)];
images = cell(numel(labels), 1);
images{1} = abs(zf);
nmse = zeros(size(images));
psnr_db = zeros(size(images));

figure('Name', 'Haar threshold sweep');
tiledlayout(2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
nexttile;
imagesc(ref, [0 peak]); axis image off;
title('Reference');

for idx = 1:numel(images)
    if idx > 1
        lambda = lambda_column(idx);
        x = reconstruct_wavelet_ista(y, mask, lambda, nIter);
        if lambda == 0
            relative_diff = norm(x - zf, 'fro') / max(norm(zf, 'fro'), eps);
            fprintf('Lambda = 0 sanity check (relative difference from zero-fill): %.3g\n', ...
                relative_diff);
        end
        images{idx} = abs(x);
    end
    squared_error = sum((images{idx}(:) - ref(:)).^2);
    nmse(idx) = squared_error / reference_energy;
    psnr_db(idx) = 10*log10(peak^2 / (squared_error / numel(ref)));

    nexttile;
    imagesc(images{idx}, [0 peak]); axis image off;
    title(sprintf('%s | NMSE %.4g', char(labels(idx)), nmse(idx)));
end
colormap gray;

results = table(labels, lambda_column, nmse, psnr_db, ...
    'VariableNames', {'Method', 'Lambda', 'NMSE', 'PSNR_dB'});
disp(results);

% Pick the lowest-NMSE positive threshold on this tuning slice.
positive_runs = find(lambda_column > 0);
[best_nmse, best_idx] = min(nmse(positive_runs));
best_row = positive_runs(best_idx);
fprintf('Best positive lambda on this slice: %g (NMSE %.4g; zero-fill %.4g)\n', ...
    lambda_column(best_row), best_nmse, nmse(1));

% Change these limits to inspect the same detail in all three images.
zoom_cols = [81 240];
zoom_rows = [81 240];
figure('Name', 'Knee detail comparison');
tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
detail_images = {ref, images{1}, images{best_row}};
detail_labels = ["Reference", labels(1), labels(best_row)];
for idx = 1:numel(detail_images)
    nexttile;
    imagesc(detail_images{idx}, [0 peak]); axis image off;
    xlim(zoom_cols);
    ylim(zoom_rows);
    title(detail_labels(idx));
end
colormap gray;
