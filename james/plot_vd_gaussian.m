%% VD Gaussian figures only, made from the saved Experiment 4 results
%  Keep this file in the same folder as exp4_full_comparison.m. It reads
%  exp4_results/results.mat and does not rerun the experiment.
%
%  Optional: make_R_images = true also reconstructs one slice per dataset at
%  every R to show how the images change (a few minutes; needs src/ and data).

make_R_images = false;
mask_to_plot  = 'VD Gaussian';      % any name in mask_names works here

this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir), this_dir = pwd; end
load(fullfile(this_dir, 'exp4_results', 'results.mat'));
out_dir = fullfile(this_dir, 'exp4_results', strrep(mask_to_plot, ' ', '_'));
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

mi = find(strcmp(mask_names, mask_to_plot));
assert(numel(mi) == 1, 'mask_to_plot must be one of mask_names.');
nD = numel(datasets);  nM = numel(method_names);  nR = numel(R_list);
nS = size(res, 5);
colors = {[0.4 0.4 0.4], [0 0.45 0.74], [0.85 0.33 0.10], [0.49 0.18 0.56]};

%% Figure 1: NMSE, PSNR and SSIM vs R (mean +/- std over slices)
fig = figure('Name', 'Metrics vs R', 'Color', 'w', 'Position', [50 50 1300 700]);
for di = 1:nD
    for k = 1:3
        subplot(nD, 3, (di-1)*3 + k); hold on;
        for me = 1:nM
            v = reshape(res(k, me, mi, :, :, di), nR, nS);
            plot(R_real, mean(v, 2), '-o', 'Color', colors{me}, ...
                'LineWidth', 1.4, 'DisplayName', method_names{me});
        end
        grid on; box on; xlim([1.5 10.5]);
        xlabel('Acceleration R'); ylabel(metric_names{k});
        title(sprintf('%s: %s', upper(datasets{di}), metric_names{k}));
        if di == 1 && k == 1, legend('Location', 'northwest'); end
    end
end
save_fig(fig, out_dir, 'metrics_vs_R');

%% Figure 2: PSNR gain over zero-fill, paired by slice
fig = figure('Name', 'PSNR gain', 'Color', 'w', 'Position', [50 50 1000 420]);
for di = 1:nD
    subplot(1, nD, di); hold on;
    zf = reshape(res(2, 1, mi, :, :, di), nR, nS);
    for me = 2:nM
        g = reshape(res(2, me, mi, :, :, di), nR, nS) - zf;
        plot(R_real, mean(g, 2), '-o', 'Color', colors{me}, ...
            'LineWidth', 1.4, 'DisplayName', method_names{me});
    end
    plot([1.5 10.5], [0 0], 'k:', 'DisplayName', 'Zero-fill');
    grid on; box on; xlim([1.5 10.5]);
    xlabel('Acceleration R'); ylabel('PSNR gain over zero-fill (dB)');
    title(upper(datasets{di}));
    if di == 1, legend('Location', 'best'); end
end
save_fig(fig, out_dir, 'psnr_gain');

%% Figure 3: saved reconstructions (top) and error maps (bottom), R = 4
for di = 1:nD
    ref = demo{di}.ref;
    e = [];
    for me = 1:nM, e = [e; abs(demo{di}.rec{mi, me}(:) - ref(:))]; end %#ok<AGROW>
    e = sort(e);  elim = e(ceil(0.995 * numel(e)));
    fig = figure('Name', [datasets{di} ' images'], 'Color', 'w', 'Position', [50 50 1400 620]);
    subplot(2, nM+1, 1);      imshow(ref, [0 1]);  title('Reference');
    subplot(2, nM+1, nM + 2); imshow(double(demo{di}.mask{mi}), [0 1]); title([mask_to_plot ' mask']);
    for me = 1:nM
        x = demo{di}.rec{mi, me};
        subplot(2, nM+1, 1 + me);        imshow(x, [0 1]);
        title(sprintf('%s, NMSE %.4f', method_names{me}, nmse_of(x, ref)));
        subplot(2, nM+1, nM + 2 + me);   imshow(abs(x - ref), [0 elim]);
        title(sprintf('%s error', method_names{me}));
    end
    save_fig(fig, out_dir, ['images_' datasets{di}]);
end

%% Optional figure 4: one slice at every R (rows = R, columns = method)
if make_R_images
    root_dir = fileparts(this_dir);
    if exist(fullfile(root_dir, 'james'), 'dir'), addpath(fullfile(root_dir, 'james')); end
    addpath(fullfile(root_dir, 'src'));
    for di = 1:nD
        slice = eval_slices(min(2, nS), di);        % same slice as figure 3
        k_raw = double(load_mri_data(file_idx(di), slice, false, datasets{di}));
        [img, k_full] = prep_slice(k_raw.', 320);
        ref = abs(img);  [nr, nc] = size(k_full);
        fig = figure('Name', [datasets{di} ' by R'], 'Color', 'w', 'Position', [50 50 1000 1400]);
        for ri = 1:nR
            rng(1);                                 % same mask as the first seed in exp4
            mask = make_one_mask(mi, nr, nc, R_list(ri), center_frac, vd_sigma, vd_poly_order);
            y = k_full .* mask;
            lam = lambda_best(:, di);
            rec = {ifft2c(y), reconstruct_wavelet_ista(y, mask, lam(2), nIter), ...
                   reconstruct_dct_ista(y, mask, lam(3), nIter), ...
                   reconstruct_tv(y, mask, lam(4), nIter)};
            for me = 1:nM
                subplot(nR, nM, (ri-1)*nM + me);
                imshow(abs(rec{me}), [0 1]);
                title(sprintf('R=%g %s, %.4f', R_list(ri), method_names{me}, ...
                    nmse_of(abs(rec{me}), ref)), 'FontSize', 8);
            end
        end
        save_fig(fig, out_dir, ['images_by_R_' datasets{di}]);
    end
end
fprintf('Figures are in %s\n', out_dir);

%% ======================= Local functions =======================
function v = nmse_of(x, ref)
    v = sum((x(:) - ref(:)).^2) / sum(ref(:).^2);
end

function mask = make_one_mask(mi, nr, nc, R, cf, vd_sigma, vd_poly)
    switch mi
        case 1, mask = make_mask_regular(nr, nc, R, cf);
        case 2, mask = make_mask(nr, nc, R, cf);
        case 3, mask = make_mask_vd_gaussian(nr, nc, R, cf, vd_sigma);
        case 4, mask = make_mask_vd_poly(nr, nc, R, cf, vd_poly);
    end
end

function save_fig(fig, out_dir, name)
    ax = findall(fig, 'Type', 'axes');
    for i = 1:numel(ax)
        try, ax(i).Toolbar.Visible = 'off'; catch, end   % keep toolbar icons out of the image
    end
    exportgraphics(fig, fullfile(out_dir, [name '.png']), 'Resolution', 200);
    fprintf('Saved %s.png\n', name);
end