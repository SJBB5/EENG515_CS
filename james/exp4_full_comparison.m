%% Experiment 4: All reconstructions x all sampling masks x acceleration, knee + brain
%  Reconstructions : zero-fill (baseline), wavelet ISTA, DCT ISTA, TV (Chambolle-Pock)
%  Sampling masks  : regular, uniform random, VD Gaussian, VD polynomial
%  Acceleration    : R = 2, 3, 4, 6, 8, 10
%  Datasets        : fastMRI knee and brain (data/raw/knee, data/raw/brain)
%
%  For each dataset, lambda is tuned per method on ONE slice (averaged over all
%  four masks so no mask is favored) and evaluated on OTHER slices.

this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir), this_dir = pwd; end
root_dir = fileparts(this_dir);
if exist(fullfile(root_dir, 'james'), 'dir'), addpath(fullfile(root_dir, 'james')); end
addpath(fullfile(root_dir, 'src'));     % added last so src/ wins over james/

%% ---------------- Parameters ----------------
quick_test    = false;                  % true = 1 slice, 1 seed, 2 R values, 20 iterations

datasets      = {'knee', 'brain'};
file_idx      = [1 1];                  % which .h5 file to use for each dataset
R_list        = [2 3 4 6 8 10];
center_frac   = 0.08;                   % fully sampled center (26 of 320 columns)
crop_size     = 320;
nIter         = 200;                    % iterations for all three methods
n_seeds       = 3;                      % seeds per random mask (regular uses 1)
vd_sigma      = 0.1;                    % VD Gaussian std dev, fraction of num_cols
vd_poly_order = 2;                      % VD polynomial exponent

tune_frac     = 0.5;                    % tuning slice, as a fraction of the volume
eval_fracs    = linspace(0.25, 0.75, 4);% evaluation slices
R_tune        = 4;
lambda_grid   = [1e-5 3e-5 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2];   % image peak = 1

R_demo        = 4;                      % acceleration shown in the image figures
demo_eval     = 2;                      % which evaluation slice to show

if quick_test
    R_list = [4 8];  n_seeds = 1;  nIter = 20;
    eval_fracs = 0.4;  demo_eval = 1;  lambda_grid = [1e-4 1e-3 1e-2];
end
% ---------------------------------------------

mask_names   = {'Regular', 'Uniform Random', 'VD Gaussian', 'VD Polynomial'};
method_names = {'Zero-fill', 'Wavelet', 'DCT', 'TV'};
metric_names = {'NMSE', 'PSNR (dB)', 'SSIM'};
mask_colors   = {[0.2 0.2 0.8], [0.8 0.2 0.2], [0.1 0.75 0.1], [0.9 0.5 0.0]};
method_colors = {[0.4 0.4 0.4], [0 0.45 0.74], [0.85 0.33 0.10], [0.49 0.18 0.56]};

nD = numel(datasets);    nR = numel(R_list);      nK = numel(mask_names);
nM = numel(method_names); nS = numel(eval_fracs); nL = numel(lambda_grid);

assert(any(R_list == R_demo), 'R_demo must be one of R_list.');
assert(round(crop_size / max(R_list)) > round(crop_size * center_frac), ...
    'center_frac is too large for the highest R: no columns left outside the center.');

out_dir = fullfile(this_dir, 'exp4_results');
if quick_test, out_dir = fullfile(this_dir, 'exp4_results_quick'); end
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

% Show which copy of each function is in use (there are two wavelet versions)
fprintf('Using:\n  %s\n  %s\n  %s\n', which('reconstruct_wavelet_ista'), ...
    which('reconstruct_dct_ista'), which('reconstruct_tv'));

%% ---------------- Results storage ----------------
res          = nan(3, nM, nK, nR, nS, nD);   % metric, method, mask, R, slice, dataset
tune_nmse    = nan(nL, nM, nD);              % lambda, method, dataset
lambda_best  = nan(nM, nD);
R_real       = nan(1, nR);
tune_slices  = nan(1, nD);
eval_slices  = nan(nS, nD);
demo         = cell(nD, 1);

%% ---------------- Main loop ----------------
t0 = tic;
for di = 1:nD
    ds = datasets{di};
    fprintf('\n=== Dataset: %s ===\n', upper(ds));

    % Choose slices by position, since knee and brain volumes differ in length
    n_total = count_slices(root_dir, ds, file_idx(di));
    to_slice = @(f) max(1, min(n_total, round(f * n_total)));
    tune_slices(di)    = to_slice(tune_frac);
    eval_slices(:, di) = to_slice(eval_fracs(:));
    assert(numel(unique([tune_slices(di); eval_slices(:, di)])) == nS + 1, ...
        'Tuning and evaluation slices overlap; change tune_frac or eval_fracs.');
    fprintf('Tuning slice %d, evaluation slices %s, of %d\n', ...
        tune_slices(di), mat2str(eval_slices(:, di)'), n_total);

    % --- Tune lambda on one slice, averaged over the four masks ---
    [img, k_full] = load_slice(ds, file_idx(di), tune_slices(di), crop_size);
    [nr, nc] = size(k_full);
    err = zeros(nL, nM, nK);
    for mi = 1:nK
        rng(0);
        mask = generate_mask(mi, nr, nc, R_tune, center_frac, vd_sigma, vd_poly_order);
        y = k_full .* mask;
        m = compute_metrics(ifft2c(y), img);
        err(:, 1, mi) = m(1);
        for me = 2:nM
            for li = 1:nL
                m = compute_metrics(reconstruct(me, y, mask, lambda_grid(li), nIter), img);
                err(li, me, mi) = m(1);
            end
        end
        fprintf('  tuned on %s mask  [%.0f s]\n', mask_names{mi}, toc(t0));
    end
    tune_nmse(:, :, di) = mean(err, 3);
    for me = 2:nM
        [best, li] = min(tune_nmse(:, me, di));
        lambda_best(me, di) = lambda_grid(li);
        fprintf('  %-8s best lambda %g (NMSE %.5f, zero-fill %.5f)\n', ...
            method_names{me}, lambda_grid(li), best, tune_nmse(1, 1, di));
        if ~quick_test && (li == 1 || li == nL)
            warning('%s: best lambda is at the edge of lambda_grid; widen the grid.', method_names{me});
        end
        if best >= tune_nmse(1, 1, di)
            warning('%s never beat zero-fill on the %s tuning slice.', method_names{me}, ds);
        end
    end

    % --- Evaluate on the other slices ---
    for si = 1:nS
        [img, k_full] = load_slice(ds, file_idx(di), eval_slices(si, di), crop_size);
        [nr, nc] = size(k_full);
        for ri = 1:nR
            for mi = 1:nK
                seeds = 1:n_seeds;
                if mi == 1, seeds = 1; end          % regular mask is deterministic
                acc = zeros(3, nM, numel(seeds));
                for sd = seeds
                    rng(sd);                        % same masks for every slice
                    [mask, lm] = generate_mask(mi, nr, nc, R_list(ri), center_frac, vd_sigma, vd_poly_order);
                    R_real(ri) = nc / nnz(lm);
                    y = k_full .* mask;
                    keep = (si == demo_eval && R_list(ri) == R_demo && sd == 1);
                    for me = 1:nM
                        x = reconstruct(me, y, mask, lambda_best(me, di), nIter);
                        acc(:, me, sd) = compute_metrics(x, img);
                        if keep, demo{di}.rec{mi, me} = abs(x); end
                    end
                    if keep
                        demo{di}.ref = abs(img);
                        demo{di}.mask{mi} = mask;
                    end
                end
                res(:, :, mi, ri, si, di) = mean(acc, 3);
            end
            fprintf('  slice %d (%d/%d), R = %g done  [%.0f s]\n', ...
                eval_slices(si, di), si, nS, R_list(ri), toc(t0));
        end
        % Save after every slice so a long run is never lost
        save(fullfile(out_dir, 'results.mat'), 'res', 'tune_nmse', 'lambda_best', ...
            'lambda_grid', 'R_list', 'R_real', 'tune_slices', 'eval_slices', 'demo', ...
            'datasets', 'mask_names', 'method_names', 'metric_names', 'nIter', ...
            'n_seeds', 'center_frac', 'vd_sigma', 'vd_poly_order', 'file_idx');
    end
end

%% ---------------- Summary table (console + CSV) ----------------
% Wins = number of slices where the method has lower NMSE than zero-fill
fid = fopen(fullfile(out_dir, 'results_table.csv'), 'w');
fprintf(fid, ['Dataset,Mask,R_requested,R_realized,Method,Lambda,NMSE_mean,NMSE_std,' ...
    'PSNR_mean,PSNR_std,SSIM_mean,SSIM_std,Wins_vs_ZF,Slices\n']);
for di = 1:nD
    fprintf('\n=== %s: mean +/- std over %d slices ===\n', upper(datasets{di}), nS);
    fprintf('%-15s %4s  %-10s %17s %15s %15s %6s\n', ...
        'Mask', 'R', 'Method', 'NMSE', 'PSNR (dB)', 'SSIM', 'Wins');
    for mi = 1:nK
        for ri = 1:nR
            for me = 1:nM
                v  = reshape(res(:, me, mi, ri, :, di), 3, nS);
                zf = reshape(res(1, 1, mi, ri, :, di), 1, nS);
                mu = mean(v, 2);  sdv = std(v, 0, 2);
                wins = sum(v(1, :) < zf);
                if me == 1, win_txt = '-'; win_csv = '';
                else, win_txt = sprintf('%d/%d', wins, nS); win_csv = sprintf('%d', wins); end
                fprintf('%-15s %4g  %-10s %8.5f+/-%.5f %7.2f+/-%.2f %7.4f+/-%.4f %6s\n', ...
                    mask_names{mi}, R_list(ri), method_names{me}, ...
                    mu(1), sdv(1), mu(2), sdv(2), mu(3), sdv(3), win_txt);
                fprintf(fid, '%s,%s,%g,%.3f,%s,%g,%.6f,%.6f,%.4f,%.4f,%.5f,%.5f,%s,%d\n', ...
                    datasets{di}, mask_names{mi}, R_list(ri), R_real(ri), method_names{me}, ...
                    lambda_best(me, di), mu(1), sdv(1), mu(2), sdv(2), mu(3), sdv(3), win_csv, nS);
            end
        end
    end
end
fclose(fid);

%% ---------------- Figure 1: lambda tuning ----------------
fig = figure('Name', 'Lambda tuning', 'Position', [50 50 1000 400]);
for di = 1:nD
    subplot(1, nD, di);
    for me = 1:nM
        if me == 1, style = '--'; else, style = '-o'; end
        semilogx(lambda_grid, tune_nmse(:, me, di), style, 'Color', method_colors{me}, ...
            'LineWidth', 1.5, 'DisplayName', method_names{me});
        hold on;
    end
    grid on; xlabel('\lambda (image peak = 1)'); ylabel('NMSE, mean over masks');
    title(sprintf('%s, slice %d, R = %g', upper(datasets{di}), tune_slices(di), R_tune));
    legend('Location', 'best');
end
save_fig(fig, out_dir, 'fig1_lambda_tuning');

%% ---------------- Figures 2-4: methods compared, one figure per metric ----------------
for k = 1:3
    fig = figure('Name', [metric_names{k} ' vs R by mask'], 'Position', [50 50 1500 700]);
    for di = 1:nD
        yl = padded_limits(res(k, :, :, :, :, di));
        for mi = 1:nK
            subplot(nD, nK, (di-1)*nK + mi); hold on;
            for me = 1:nM
                v = reshape(res(k, me, mi, :, :, di), nR, nS);
                errorbar(R_real, mean(v, 2), std(v, 0, 2), '-o', 'Color', method_colors{me}, ...
                    'LineWidth', 1.3, 'DisplayName', method_names{me});
            end
            ylim(yl); grid on; box on;
            xlabel('Acceleration R'); ylabel(metric_names{k});
            title(sprintf('%s: %s', upper(datasets{di}), mask_names{mi}));
            if di == 1 && mi == 1, legend('Location', 'best', 'FontSize', 8); end
        end
    end
    files = {'fig2_nmse_by_mask', 'fig3_psnr_by_mask', 'fig4_ssim_by_mask'};
    save_fig(fig, out_dir, files{k});
end

%% ---------------- Figure 5: masks compared, one panel per method ----------------
fig = figure('Name', 'NMSE vs R by method', 'Position', [50 50 1500 700]);
for di = 1:nD
    yl = padded_limits(res(1, :, :, :, :, di));
    for me = 1:nM
        subplot(nD, nM, (di-1)*nM + me); hold on;
        for mi = 1:nK
            v = reshape(res(1, me, mi, :, :, di), nR, nS);
            errorbar(R_real, mean(v, 2), std(v, 0, 2), '-o', 'Color', mask_colors{mi}, ...
                'LineWidth', 1.3, 'DisplayName', mask_names{mi});
        end
        ylim(yl); grid on; box on;
        xlabel('Acceleration R'); ylabel('NMSE');
        title(sprintf('%s: %s', upper(datasets{di}), method_names{me}));
        if di == 1 && me == 1, legend('Location', 'best', 'FontSize', 8); end
    end
end
save_fig(fig, out_dir, 'fig5_nmse_by_method');

%% ---------------- Figure 6: paired PSNR gain over zero-fill ----------------
fig = figure('Name', 'PSNR gain over zero-fill', 'Position', [50 50 1500 700]);
gain = res(2, 2:nM, :, :, :, :) - repmat(res(2, 1, :, :, :, :), [1 nM-1 1 1 1 1]);
for di = 1:nD
    yl = padded_limits([reshape(gain(:, :, :, :, :, di), [], 1); 0]);
    for mi = 1:nK
        subplot(nD, nK, (di-1)*nK + mi); hold on;
        for me = 2:nM
            v = reshape(gain(1, me-1, mi, :, :, di), nR, nS);
            errorbar(R_real, mean(v, 2), std(v, 0, 2), '-o', 'Color', method_colors{me}, ...
                'LineWidth', 1.3, 'DisplayName', method_names{me});
        end
        plot([min(R_real) max(R_real)], [0 0], 'k:', 'DisplayName', 'Zero-fill');
        ylim(yl); grid on; box on;
        xlabel('Acceleration R'); ylabel('PSNR gain (dB)');
        title(sprintf('%s: %s', upper(datasets{di}), mask_names{mi}));
        if di == 1 && mi == 1, legend('Location', 'best', 'FontSize', 8); end
    end
end
save_fig(fig, out_dir, 'fig6_psnr_gain');

%% ---------------- Figures 7-8: reconstructions and error maps ----------------
for di = 1:nD
    ref = demo{di}.ref;
    e = [];
    for j = 1:numel(demo{di}.rec), e = [e; abs(demo{di}.rec{j}(:) - ref(:))]; end %#ok<AGROW>
    e = sort(e);  elim = e(ceil(0.995 * numel(e)));      % shared error scale

    for kind = 1:2
        if kind == 1, what = 'reconstructions'; else, what = 'errors'; end
        fig = figure('Name', sprintf('%s %s', datasets{di}, what), 'Position', [50 50 1300 1050]);
        for mi = 1:nK
            subplot(nK, nM+2, (mi-1)*(nM+2) + 1);
            imshow(double(demo{di}.mask{mi}), [0 1]); title(mask_names{mi}, 'FontSize', 9);
            subplot(nK, nM+2, (mi-1)*(nM+2) + 2);
            imshow(ref, [0 1]); title('Reference', 'FontSize', 9);
            for me = 1:nM
                subplot(nK, nM+2, (mi-1)*(nM+2) + 2 + me);
                x = demo{di}.rec{mi, me};
                if kind == 1, imshow(x, [0 1]); else, imshow(abs(x - ref), [0 elim]); end
                nmse = sum((x(:) - ref(:)).^2) / sum(ref(:).^2);
                title(sprintf('%s, NMSE %.4f', method_names{me}, nmse), 'FontSize', 9);
            end
        end
        files = {'fig7_recon', 'fig8_error'};
        save_fig(fig, out_dir, sprintf('%s_%s', files{kind}, datasets{di}));
    end
end

%% ---------------- Figure 9: masks and point-spread functions ----------------
fig = figure('Name', 'Masks and PSF', 'Position', [50 50 1400 600]);
xpix = (1:crop_size) - (floor(crop_size/2) + 1);
for mi = 1:nK
    rng(1);
    [mask, lm] = generate_mask(mi, crop_size, crop_size, R_demo, center_frac, vd_sigma, vd_poly_order);
    psf = abs(ifft2c(double(mask)));
    psf = psf(floor(crop_size/2) + 1, :);
    subplot(2, nK, mi); imshow(double(mask), [0 1]);
    title(sprintf('%s (%d columns)', mask_names{mi}, nnz(lm)));
    subplot(2, nK, nK + mi);
    plot(xpix, 20*log10(psf / max(psf) + eps), 'Color', mask_colors{mi}, 'LineWidth', 1);
    ylim([-60 5]); xlim([xpix(1) xpix(end)]); grid on;
    xlabel('Pixels from center'); ylabel('PSF (dB)');
end
save_fig(fig, out_dir, 'fig9_masks_psf');

fprintf('\nDone in %.0f min. Results in %s\n', toc(t0)/60, out_dir);

%% ======================= Local functions =======================
function n = count_slices(root_dir, ds, file_idx)
    raw_dir = fullfile(root_dir, 'data', 'raw', ds);
    files = dir(fullfile(raw_dir, '**', '*.h5'));
    if isempty(files)
        load_mri_data(1, 1, false, ds);      % extracts the .tar on first use
        files = dir(fullfile(raw_dir, '**', '*.h5'));
    end
    meta = h5info(fullfile(files(file_idx).folder, files(file_idx).name), '/kspace');
    n = meta.Dataspace.Size(end);
end

function [img, k_full] = load_slice(ds, file_idx, slice, crop_size)
    k_raw = double(load_mri_data(file_idx, slice, false, ds));
    assert(all(size(k_raw) >= crop_size), ...
        '%s file %d is %dx%d, smaller than crop_size = %d; try another file_idx.', ...
        ds, file_idx, size(k_raw, 2), size(k_raw, 1), crop_size);
    [img, k_full] = prep_slice(k_raw.', crop_size);     % normalizes image peak to 1
end

function [mask, lm] = generate_mask(mi, nr, nc, R, cf, vd_sigma, vd_poly)
    switch mi
        case 1, [mask, lm] = make_mask_regular(nr, nc, R, cf);
        case 2, [mask, lm] = make_mask(nr, nc, R, cf);
        case 3, [mask, lm] = make_mask_vd_gaussian(nr, nc, R, cf, vd_sigma);
        case 4, [mask, lm] = make_mask_vd_poly(nr, nc, R, cf, vd_poly);
    end
end

function x = reconstruct(me, y, mask, lambda, nIter)
    switch me
        case 1, x = ifft2c(y);
        case 2, x = reconstruct_wavelet_ista(y, mask, lambda, nIter);
        case 3, x = reconstruct_dct_ista(y, mask, lambda, nIter);
        case 4, x = reconstruct_tv(y, mask, lambda, nIter);
    end
end

function m = compute_metrics(x, img)
    % Magnitude images; returns [NMSE; PSNR; SSIM]
    a = abs(x);  b = abs(img);  peak = max(b(:));
    m = [norm(a - b, 'fro')^2 / norm(b, 'fro')^2; ...
         10*log10(peak^2 / mean((a(:) - b(:)).^2)); ...
         ssim(a, b, 'DynamicRange', peak)];
end

function yl = padded_limits(v)
    lo = min(v(:));  hi = max(v(:));  pad = 0.08 * max(hi - lo, eps);
    yl = [lo - pad, hi + pad];
end

function save_fig(fig, out_dir, name)
    exportgraphics(fig, fullfile(out_dir, [name '.png']), 'Resolution', 200);
    fprintf('Saved %s.png\n', name);
end