%% Experiment 6: Joint TV + Haar reconstruction
experiment_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(experiment_dir), 'src'));

file_idx = 1;
slice_idx = [];             % Middle slice
crop_size = 320;
accel = 4;
center_frac = 0.08;
seed = 0;
nIter = 200;               % Iterations per reconstruction
tv_weights = [1e-5; 3e-5; 1e-4; 3e-4; 1e-3; 3e-3; 1e-2];

haar_weights = [1e-5, 3e-5, 1e-4, 3e-4];

k_raw = double(load_mri_data(file_idx, slice_idx));
[img, k_full] = prep_slice(k_raw.', crop_size);
[zf, y, mask, info] = zero_filled_baseline(k_full, accel, center_frac, seed);
fprintf('Requested R = %g, realized R = %.2f (%d sampled columns)\n', ...
    accel, info.actual_accel, info.num_sampled_cols);

ref = abs(img);
peak = max(ref(:));
energy = norm(ref, 'fro')^2;
assert(isfinite(energy) && energy > 0, "Expected a finite, nonzero reference.");
nmse = @(x) norm(abs(x) - ref, "fro")^2 / energy;
assert(all(mod(size(y), 2) == 0), 'One-level Haar requires even image dimensions.');

% Reproduce the TV-only sweep with the same initialization and step size.
tv_nmse = zeros(size(tv_weights));
best_tv_nmse = Inf;
for i = 1:numel(tv_weights)
    fprintf('TV only: lambda = %g\n', tv_weights(i));
    x = joint_reconstruction(y, mask, tv_weights(i), 0, nIter);
    tv_nmse(i) = nmse(x);
    if tv_nmse(i) < best_tv_nmse
        best_tv_nmse = tv_nmse(i);
        best_tv_image = abs(x);
        best_tv_index = i;
    end
end

% Try the best TV weight and its immediate neighbors from the TV-only grid.
nearby = max(1, best_tv_index-1):min(numel(tv_weights), best_tv_index+1);
scores = zeros(numel(nearby), numel(haar_weights));
best_joint_nmse = Inf;
for i = 1:numel(nearby)
    tv_weight = tv_weights(nearby(i));
    for j = 1:numel(haar_weights)
        haar_weight = haar_weights(j);
        fprintf('TV + Haar: lambda_TV = %g, lambda_Haar = %g\n', ...
            tv_weight, haar_weight);
        x = joint_reconstruction(y, mask, tv_weight, haar_weight, nIter);
        scores(i, j) = nmse(x);
        if scores(i, j) < best_joint_nmse
            best_joint_nmse = scores(i, j);
            best_joint_tv = tv_weight;
            best_joint_haar = haar_weight;
            best_joint_image = abs(x);
        end
    end
end

[tv_grid, haar_grid] = ndgrid(tv_weights(nearby), haar_weights);
sweep = table([tv_weights; tv_grid(:)], [zeros(size(tv_weights)); haar_grid(:)], ...
    [tv_nmse; scores(:)], 'VariableNames', {'Lambda_TV', 'Lambda_Haar', 'NMSE'});
disp(sortrows(sweep, 'NMSE'));

errors = [nmse(zf); best_tv_nmse; best_joint_nmse];
results = table(["Zero-fill"; "TV only"; "TV + Haar"], ...
    [0; tv_weights(best_tv_index); best_joint_tv], [0; 0; best_joint_haar], ...
    errors, 10*log10(peak^2 * numel(ref) ./ (errors * energy)), ...
    'VariableNames', {'Method', 'Lambda_TV', 'Lambda_Haar', 'NMSE', 'PSNR_dB'});
disp(results);
fprintf('Hybrid vs. best TV-only NMSE reduction: %+.3f%%\n', ...
    100 * (best_tv_nmse - best_joint_nmse) / best_tv_nmse);

figure('Name', 'Joint TV + Haar comparison');
tiledlayout(2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
images = {ref, abs(zf), best_tv_image, best_joint_image};
labels = ["Reference"; compose("%s | %.5f", results.Method, errors)];
error_limit = max([abs(images{2}(:)-ref(:)); ...
    abs(images{3}(:)-ref(:)); abs(images{4}(:)-ref(:)); eps]);
for i = 1:4
    nexttile(i);
    imagesc(images{i}, [0 peak]);
    axis image off;
    title(labels(i));
    if i > 1
        nexttile(i+4);
        imagesc(abs(images{i}-ref), [0 error_limit]);
        axis image off;
        title('Absolute error');
    end
end
colormap gray;

function x = joint_reconstruction(y, mask, tv_weight, haar_weight, nIter)
    % Chambolle-Pock for 0.5*||A*x-y||^2 + tv_weight*TV(x)
    % + haar_weight*||W*x||_1.
    step = 0.99 / 3;
    x = ifft2c(mask .* y);
    xbar = x;
    q = zeros(size(y));
    px = zeros(size(x));
    py = zeros(size(x));
    haar_dual = zeros(size(x, 1)/2, size(x, 2)/2, 3);

    for iter = 1:nIter
        q = (q + step * (mask .* fft2c(xbar) - y)) / (1 + step);

        px = px + step * (circshift(xbar, -1, 2) - xbar);
        py = py + step * (circshift(xbar, -1, 1) - xbar);
        scale = max(1, hypot(abs(px), abs(py)) / tv_weight);
        px = px ./ scale;
        py = py ./ scale;

        grad_adjoint = circshift(px, 1, 2) - px + circshift(py, 1, 1) - py;
        update = ifft2c(mask .* q) + grad_adjoint;
        if haar_weight > 0
            haar_dual = haar_dual + step * haar_details(xbar);
            haar_dual = haar_dual ./ max(1, abs(haar_dual) / haar_weight);
            update = update + haar_adjoint(haar_dual);
        end

        x_prev = x;
        x = x - step * update;
        xbar = 2*x - x_prev;
    end
end

function details = haar_details(x)
    a = x(1:2:end, 1:2:end);
    b = x(1:2:end, 2:2:end);
    c = x(2:2:end, 1:2:end);
    d = x(2:2:end, 2:2:end);
    details = cat(3, a-b+c-d, a+b-c-d, a-b-c+d) / 2;
end

function x = haar_adjoint(details)
    h = details(:, :, 1);
    v = details(:, :, 2);
    d = details(:, :, 3);
    x = zeros(2*size(h), 'like', details);
    x(1:2:end, 1:2:end) = ( h+v+d) / 2;
    x(1:2:end, 2:2:end) = (-h+v-d) / 2;
    x(2:2:end, 1:2:end) = ( h-v-d) / 2;
    x(2:2:end, 2:2:end) = (-h-v+d) / 2;
end

