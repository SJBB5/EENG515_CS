this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir), this_dir = pwd; end
root_dir = fileparts(fileparts(this_dir));
addpath(fullfile(root_dir, 'src'));

fig_dir = fullfile(this_dir, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

%% Parameters
datasets          = {'knee', 'brain'};
accel_values      = linspace(2,8, 7);        % R values to sweep
center_fracs      = [0.0, 0.08, 0.16];   % center fraction values to sweep
n_seeds           = 5;                    % random seeds for stochastic masks
lambda            = 0.0001;              % wavelet ISTA regularization
nIter             = 500;                 % ISTA iterations
crop_size         = 320;
n_slices_to_use   = 5;                   % slices averaged per condition (25%-75% of volume)
vd_gaussian_sigma = 0.1;                 % Gaussian sigma as fraction of num_cols
vd_poly_order     = 2;                   % polynomial exponent for VD poly mask

% Index references for specific figures (must match arrays above)
ci_visual = 2;   % center_fracs(2) = 0.08  -- used for visual and PSF figures
ri_visual = 3;   % accel_values(3) = 6     -- used for visual figure
ri_table  = 2;   % accel_values(2) = 4     -- used for table and center_frac figure

mask_names  = {'Regular', 'Uniform Random', 'VD Gaussian', 'VD Polynomial'};
mask_colors = {[0.2 0.2 0.8], [0.8 0.2 0.2], [0.1 0.75 0.1], [0.9 0.5 0.0]};
n_ds    = numel(datasets);
n_R     = numel(accel_values);
n_cf    = numel(center_fracs);
n_masks = numel(mask_names);

%% Pre-allocate results
% 6-D accumulator: (dataset, center_frac, R, mask, seed, slice)
psnr_cs_sl = nan(n_ds, n_cf, n_R, n_masks, n_seeds, n_slices_to_use);
nmse_cs_sl = nan(n_ds, n_cf, n_R, n_masks, n_seeds, n_slices_to_use);
psnr_zf_sl = nan(n_ds, n_cf, n_R, n_masks, n_seeds, n_slices_to_use);
nmse_zf_sl = nan(n_ds, n_cf, n_R, n_masks, n_seeds, n_slices_to_use);

vis     = cell(n_ds, n_masks + 1);  % images for visual figure
vis_sli = ceil(n_slices_to_use / 2); % middle slice used for visual figure

%% Main computation loop
for di = 1:n_ds
    ds = datasets{di};
    fprintf('\n=== Dataset: %s ===\n', upper(ds));

    % Find total slice count and pick n_slices_to_use evenly from 25%-75%
    raw_dir  = fullfile(root_dir, 'data', 'raw', ds);
    h5_files = dir(fullfile(raw_dir, '**', '*.h5'));
    h5_meta  = h5info(fullfile(h5_files(1).folder, h5_files(1).name), '/kspace');
    n_total  = h5_meta.Dataspace.Size(end);
    slice_indices = max(1, min(n_total, ...
                    round(linspace(0.25, 0.75, n_slices_to_use) * n_total)));
    fprintf('  Using slices: [%s] of %d total\n', num2str(slice_indices), n_total);

    for sli = 1:n_slices_to_use
        sl = slice_indices(sli);
        fprintf('  Slice %d/%d (index %d)\n', sli, n_slices_to_use, sl);
        kspace_raw = double(load_mri_data(1, sl, false, ds));
        [img, k_full] = prep_slice(kspace_raw.', crop_size);
        [nr, nc] = size(k_full);

        for ci = 1:n_cf
            cf = center_fracs(ci);
            for ri = 1:n_R
                R = accel_values(ri);
                for mi = 1:n_masks
                    seeds = 1:n_seeds;
                    if mi == 1, seeds = 1; end  % regular mask is deterministic

                    for si = seeds
                        rng(si - 1);  % reset each time so mask is identical across slices
                        [mask, ~] = generate_mask(mi, nr, nc, R, cf, ...
                                                  vd_gaussian_sigma, vd_poly_order);
                        y  = k_full .* mask;
                        zf = ifft2c(y);
                        x  = reconstruct_wavelet_ista(y, mask, lambda, nIter);

                        mz = compute_metrics(zf, img);
                        mc = compute_metrics(x,  img);

                        psnr_zf_sl(di,ci,ri,mi,si,sli) = mz.psnr;
                        nmse_zf_sl(di,ci,ri,mi,si,sli) = mz.nmse;
                        psnr_cs_sl(di,ci,ri,mi,si,sli) = mc.psnr;
                        nmse_cs_sl(di,ci,ri,mi,si,sli) = mc.nmse;

                        % Store images for visual figure (middle slice, ci_visual, ri_visual, si=1)
                        if sli == vis_sli && ci == ci_visual && ri == ri_visual && si == 1
                            vis{di, mi} = struct('mask', mask, 'cs', x, 'zf', zf);
                            if isempty(vis{di, n_masks+1})
                                vis{di, n_masks+1} = struct('img', img);
                            end
                        end
                    end
                end
            end
        end
    end
end

% Average over slices (dim 6) -> final 5-D result arrays
psnr_cs = mean(psnr_cs_sl, 6);
nmse_cs = mean(nmse_cs_sl, 6);
psnr_zf = mean(psnr_zf_sl, 6);
nmse_zf = mean(nmse_zf_sl, 6);

save(fullfile(fig_dir, 'results.mat'), ...
    'psnr_cs', 'nmse_cs', 'psnr_zf', 'nmse_zf', ...
    'datasets', 'accel_values', 'center_fracs', 'mask_names', ...
    'lambda', 'nIter', 'vd_gaussian_sigma', 'vd_poly_order');
fprintf('\nAll results saved to figures/results.mat\n');

%% Figure 1: Sampling Masks and PSF
% Generated on a 320x320 grid at R=4, cf=center_fracs(ci_visual)
nr0 = crop_size; nc0 = crop_size;
R0 = 4; cf0 = center_fracs(ci_visual);
fig = figure('Visible', 'off', 'Position', [0 0 1400 500]);
for mi = 1:n_masks
    rng(0);
    [m0, ~] = generate_mask(mi, nr0, nc0, R0, cf0, vd_gaussian_sigma, vd_poly_order);
    psf = abs(ifft2c(double(m0)));
    psf = psf / max(psf(:));

    subplot(2, n_masks, mi);
    imshow(m0, []); title(mask_names{mi}, 'FontSize', 11);
    if mi == 1, ylabel('Mask', 'FontSize', 11); end

    subplot(2, n_masks, n_masks + mi);
    imshow(psf .^ 0.3, []);  % gamma compress to reveal sidelobe structure
    if mi == 1, ylabel('PSF', 'FontSize', 11); end
end
sgtitle(sprintf('Sampling Masks and PSF  (R=%d, center\\_frac=%.2f)', R0, cf0), ...
    'FontSize', 13, 'FontWeight', 'bold');
out = fullfile(fig_dir, 'fig1_masks_psf.png');
exportgraphics(fig, out, 'Resolution', 150); close(fig);
fprintf('Saved fig1_masks_psf.png\n');

%% Figure 2: PSNR and NMSE vs R (one figure per dataset)
% Compares the 4 CS sampling methods directly. Zero-fill shown separately in Fig 3.

for di = 1:n_ds
    ds = datasets{di};
    fig = figure('Visible', 'off', 'Position', [0 0 1400 600]);

    for ci = 1:n_cf
        cf = center_fracs(ci);

        % --- PSNR row ---
        subplot(2, n_cf, ci); hold on;
        for mi = 1:n_masks
            mu = nan(n_R, 1);
            for ri = 1:n_R
                v = squeeze(psnr_cs(di,ci,ri,mi,:)); v = v(isfinite(v));
                if ~isempty(v), mu(ri) = median(v); end
            end
            plot(accel_values, mu, '-o', 'Color', mask_colors{mi}, ...
                'LineWidth', 1.5, 'MarkerFaceColor', mask_colors{mi}, ...
                'DisplayName', mask_names{mi});
        end
        xlabel('Acceleration R'); ylabel('PSNR (dB)');
        title(sprintf('center\\_frac=%.2f', cf)); grid on;
        if ci == n_cf, legend('Location', 'northeast', 'FontSize', 8); end

        % --- NMSE row ---
        subplot(2, n_cf, n_cf + ci); hold on;
        for mi = 1:n_masks
            mu = nan(n_R, 1);
            for ri = 1:n_R
                v = squeeze(nmse_cs(di,ci,ri,mi,:)); v = v(isfinite(v));
                if ~isempty(v), mu(ri) = median(v); end
            end
            plot(accel_values, mu, '-o', 'Color', mask_colors{mi}, ...
                'LineWidth', 1.5, 'MarkerFaceColor', mask_colors{mi}, ...
                'DisplayName', mask_names{mi});
        end
        xlabel('Acceleration R'); ylabel('NMSE'); grid on;
        title(sprintf('center\\_frac=%.2f', cf));
    end

    sgtitle(sprintf('CS Reconstruction Quality vs R  —  %s', upper(ds)), ...
        'FontSize', 13, 'FontWeight', 'bold');
    out = fullfile(fig_dir, sprintf('fig2_quality_vs_R_%s.png', ds));
    exportgraphics(fig, out, 'Resolution', 150); close(fig);
    fprintf('Saved fig2_quality_vs_R_%s.png\n', ds);
end

%% Figure 3: Visual reconstruction grid (R=accel_values(ri_visual), cf=center_fracs(ci_visual))
for di = 1:n_ds
    ds   = datasets{di};
    img_ref = vis{di, n_masks+1}.img;
    peak    = max(abs(img_ref(:)));

    % Consistent error colorscale: 97th percentile across all reconstructions
    err_max = 0;
    for mi = 1:n_masks
        e = abs(abs(vis{di,mi}.cs) - abs(img_ref));
        e_sorted = sort(e(:));
        err_max = max(err_max, e_sorted(round(0.97 * numel(e_sorted))));
    end
    e_zf = abs(abs(vis{di,2}.zf) - abs(img_ref));
    e_sorted = sort(e_zf(:));
    err_max = max(err_max, e_sorted(round(0.97 * numel(e_sorted))));

    n_rows = n_masks + 1;  % zero-fill + 4 mask types
    fig = figure('Visible', 'off', 'Position', [0 0 900 1300]);

    % Row 1: zero-fill using uniform random mask
    zf_img = vis{di, 2}.zf;
    zf_msk = vis{di, 2}.mask;
    subplot(n_rows, 3, 1); imshow(zf_msk, []);
        ylabel('Zero-fill', 'FontSize', 9); title('Mask', 'FontSize', 10);
    subplot(n_rows, 3, 2); imshow(abs(zf_img), [0 peak]);
        title('Reconstruction', 'FontSize', 10);
    subplot(n_rows, 3, 3); imshow(abs(abs(zf_img) - abs(img_ref)), [0 err_max]);
        title('Error', 'FontSize', 10);

    % Rows 2-5: CS reconstruction per mask type
    for mi = 1:n_masks
        base    = (mi + 1) * 3;
        cs_img  = vis{di, mi}.cs;
        mask_mi = vis{di, mi}.mask;
        subplot(n_rows, 3, base-2); imshow(mask_mi, []);
            ylabel(mask_names{mi}, 'FontSize', 9);
        subplot(n_rows, 3, base-1); imshow(abs(cs_img), [0 peak]);
        subplot(n_rows, 3, base);   imshow(abs(abs(cs_img) - abs(img_ref)), [0 err_max]);
    end

    sgtitle(sprintf('Visual Comparison  —  %s  (R=%d, cf=%.2f)', ...
        upper(ds), accel_values(ri_visual), center_fracs(ci_visual)), ...
        'FontSize', 12, 'FontWeight', 'bold');
    out = fullfile(fig_dir, sprintf('fig3_visual_%s.png', ds));
    exportgraphics(fig, out, 'Resolution', 150); close(fig);
    fprintf('Saved fig3_visual_%s.png\n', ds);
end

%% Figure 4: Center fraction sensitivity (R=accel_values(ri_table))
for di = 1:n_ds
    ds = datasets{di};
    fig = figure('Visible', 'off', 'Position', [0 0 700 450]);
    hold on;

    for mi = 1:n_masks
        psnr_cf = zeros(1, n_cf);
        for ci = 1:n_cf
            v = squeeze(psnr_cs(di, ci, ri_table, mi, :));
            psnr_cf(ci) = median(v(isfinite(v)));
        end
        plot(center_fracs, psnr_cf, '-o', 'Color', mask_colors{mi}, ...
            'LineWidth', 1.5, 'MarkerFaceColor', mask_colors{mi}, ...
            'DisplayName', mask_names{mi});
    end

    xlabel('Center fraction'); ylabel('PSNR (dB)');
    title(sprintf('Center Fraction Sensitivity  —  %s  (R=%d)', ...
        upper(ds), accel_values(ri_table)));
    legend('Location', 'best', 'FontSize', 9); grid on;
    out = fullfile(fig_dir, sprintf('fig4_centerfrac_%s.png', ds));
    exportgraphics(fig, out, 'Resolution', 150); close(fig);
    fprintf('Saved fig4_centerfrac_%s.png\n', ds);
end

%% Summary table: R=accel_values(ri_table), cf=center_fracs(ci_visual)
fid = fopen(fullfile(fig_dir, 'results_table.csv'), 'w');
fprintf(fid, 'Dataset,Mask,PSNR_CS,NMSE_CS,PSNR_ZF,NMSE_ZF\n');
for di = 1:n_ds
    for mi = 1:n_masks
        v  = squeeze(psnr_cs(di, ci_visual, ri_table, mi, :)); p  = median(v(isfinite(v)));
        v  = squeeze(nmse_cs(di, ci_visual, ri_table, mi, :)); n  = median(v(isfinite(v)));
        v  = squeeze(psnr_zf(di, ci_visual, ri_table, mi, :)); pz = median(v(isfinite(v)));
        v  = squeeze(nmse_zf(di, ci_visual, ri_table, mi, :)); nz = median(v(isfinite(v)));
        fprintf(fid, '%s,%s,%.4f,%.6f,%.4f,%.6f\n', ...
            datasets{di}, mask_names{mi}, p, n, pz, nz);
    end
end
fclose(fid);
fprintf('Saved results_table.csv\n');

%% Helper functions

function [mask, lm] = generate_mask(mi, nr, nc, R, cf, vd_sigma, vd_poly)
    switch mi
        case 1, [mask, lm] = make_mask_regular(nr, nc, R, cf);
        case 2, [mask, lm] = make_mask(nr, nc, R, cf);
        case 3, [mask, lm] = make_mask_vd_gaussian(nr, nc, R, cf, vd_sigma);
        case 4, [mask, lm] = make_mask_vd_poly(nr, nc, R, cf, vd_poly);
    end
end

function m = compute_metrics(a, b)
    peak   = max(abs(b(:)));
    a = abs(a); b = abs(b);
    m.nmse = norm(a - b, 'fro')^2 / norm(b, 'fro')^2;
    m.psnr = 10 * log10(peak^2 / mean((a(:) - b(:)).^2));
end
