%% Slide figures (dark background) for the DCT slide and the Insights slide
%  Figure 1 (Insights slide): NMSE (and SSIM) vs R, all three methods
%  Figure 2 (Insights slide, optional): paired difference vs zero-fill
%  Figure 3 (DCT slide): zero-fill error, DCT error, DCT - zero-fill on ONE shared scale
%
%  Run exp3_full_comparison.m first (needs res and Rreal in the workspace),
%  or save them with:  save('exp3_results.mat','res','Rreal')

this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir), this_dir = pwd; end
addpath(fullfile(fileparts(this_dir), 'src'));
addpath(fullfile(fileparts(this_dir), 'james'));

%% ---------------- Options ----------------
show_regular = false;   % true = also draw regular-mask curves (dashed)
show_ssim    = true;    % true = NMSE and SSIM side by side; false = NMSE only
make_paired  = true;    % also make the paired-difference figure

file_idx    = 1;        % settings for the DCT error-map figure
demo_slice  = 21;
R_demo      = 6;
center_frac = 0.08;
nIter       = 200;
crop_size   = 320;
if exist('lambda_dct', 'var'), lam = lambda_dct; else, lam = 1e-6; end
% -----------------------------------------

%% ---------------- Load Exp 3 results ----------------
if ~exist('res', 'var') || ~exist('Rreal', 'var')
    if exist('exp3_results.mat', 'file')
        load('exp3_results.mat', 'res', 'Rreal');
    else
        error('Run exp3_full_comparison.m first, or save res and Rreal to exp3_results.mat.');
    end
end
nR = size(res, 4);  nS = size(res, 5);
Rreal = Rreal(:);

methodNames = ["Zero-fill", "Wavelet ISTA", "DCT ISTA"];
patNames    = ["random", "regular"];
cols    = [0.80 0.80 0.80;  0.35 0.75 1.00;  1.00 0.55 0.15];
lwidth  = [3.5 2 2];
markers = {'none', 's', 'd'};
pats    = 1;  if show_regular, pats = 1:2; end

%% ---------------- Figure 1: metrics vs R ----------------
metricIdx   = 1;  metricLabels = "NMSE";
if show_ssim, metricIdx = [1 2]; metricLabels = ["NMSE", "SSIM"]; end
nPan = numel(metricIdx);

fig1 = figure('Color', 'k', 'Position', [100 100 520*nPan 450]);
tl = tiledlayout(1, nPan, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:nPan
    ax = nexttile; hold(ax, 'on');
    for p = pats
        ls = '-';  if p == 2, ls = '--'; end
        for m = 1:3
            v = reshape(mean(res(metricIdx(k), m, p, :, :), 5), nR, 1);
            name = methodNames(m);
            if show_regular, name = name + " (" + patNames(p) + ")"; end
            plot(ax, Rreal, v, 'LineStyle', ls, 'Marker', markers{m}, 'Color', cols(m, :), ...
                'LineWidth', lwidth(m), 'MarkerSize', 7, 'DisplayName', char(name));
        end
    end
    styleAx(ax);
    xlabel(ax, 'Realized acceleration R', 'Color', 'w');
    ylabel(ax, metricLabels(k), 'Color', 'w');
    title(ax, metricLabels(k) + " vs acceleration", 'Color', 'w', 'FontSize', 16);
    if k == 1
        lg = legend(ax, 'Location', 'best', 'TextColor', 'w', 'Box', 'off', 'FontSize', 12);
    end
end
title(tl, sprintf('Mean over %d slices, fastMRI single-coil knee (curves overlap)', nS), ...
    'Color', [0.8 0.8 0.8], 'FontSize', 12);
exportgraphics(fig1, 'fig_insights_metrics_vs_R.png', 'Resolution', 300, 'BackgroundColor', 'k');

%% ---------------- Figure 2: paired differences vs zero-fill ----------------
if make_paired
    fig2 = figure('Color', 'k', 'Position', [100 100 620 450]);
    ax = axes(fig2); hold(ax, 'on');
    for p = pats
        ls = '-';  if p == 2, ls = '--'; end
        for m = 2:3
            d = reshape(res(1, m, p, :, :) - res(1, 1, p, :, :), nR, nS);
            name = methodNames(m);
            if show_regular, name = name + " (" + patNames(p) + ")"; end
            errorbar(ax, Rreal, mean(d, 2), std(d, 0, 2), 'LineStyle', ls, 'Marker', markers{m}, ...
                'Color', cols(m, :), 'LineWidth', 1.8, 'CapSize', 5, 'DisplayName', char(name));
        end
    end
    yline(ax, 0, 'w', 'HandleVisibility', 'off');
    styleAx(ax);
    xlabel(ax, 'Realized acceleration R', 'Color', 'w');
    ylabel(ax, 'NMSE difference (method - zero-fill)', 'Color', 'w');
    title(ax, 'Negative = better than zero-fill', 'Color', 'w', 'FontSize', 14);
    legend(ax, 'Location', 'best', 'TextColor', 'w', 'Box', 'off', 'FontSize', 12);
    exportgraphics(fig2, 'fig_insights_paired_diff.png', 'Resolution', 300, 'BackgroundColor', 'k');
end

%% ---------------- Figure 3: DCT error maps on a shared scale ----------------
k_raw = double(load_mri_data(file_idx, demo_slice));
[img, k_full] = prep_slice(k_raw.', crop_size);
sc = max(abs(img(:)));  img = img / sc;  k_full = k_full / sc;   % image peak = 1
ref = abs(img);
[nrow, ncol] = size(k_full);

rng(1);
m1   = makeMaskRandom(ncol, R_demo, center_frac);
mask = repmat(m1, nrow, 1);
y    = k_full .* mask;
zf   = abs(ifft2c(y));
dc   = abs(reconstruct_dct_ista(y, mask, lam, nIter));

e_zf = zf - ref;  e_dc = dc - ref;  d = dc - zf;
elim = pct(abs(e_zf), 99.5);                       % shared scale set by the zero-fill error
nm = @(e) sum(e(:).^2) / sum(ref(:).^2);

fig3 = figure('Color', 'k', 'Position', [100 100 1300 480]);
tl = tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
imgs   = {e_zf, e_dc, d};
titles = {sprintf('Zero-fill error (NMSE %.4f)', nm(e_zf)), ...
          sprintf('DCT error (NMSE %.4f)', nm(e_dc)), ...
          sprintf('DCT - zero-fill (max |diff| = %.1e)', max(abs(d(:))))};
for i = 1:3
    ax = nexttile;
    imagesc(ax, imgs{i}, [-elim elim]);
    axis(ax, 'image', 'off');
    colormap(ax, bwr(256));
    title(ax, titles{i}, 'Color', 'w', 'FontSize', 13);
    if i == 3
        cb = colorbar(ax);  cb.Color = 'w';
    end
end
title(tl, sprintf('Slice %d, R = %.1f, \\lambda = %g, all panels on the same scale (\\pm%.3f)', ...
    demo_slice, ncol / nnz(m1), lam, elim), 'Color', [0.8 0.8 0.8], 'FontSize', 12);
exportgraphics(fig3, 'fig_dct_error_maps.png', 'Resolution', 300, 'BackgroundColor', 'k');

fprintf('Saved: fig_insights_metrics_vs_R.png, fig_dct_error_maps.png%s\n', ...
    ternary(make_paired, ', fig_insights_paired_diff.png', ''));

%% ======================= Local functions =======================
function m1 = makeMaskRandom(N, R, center_frac)
    % 1 x N logical mask: fully sampled center band + random columns, round(N/R) total
    nTotal = round(N / R);
    nc     = round(center_frac * N);
    c0     = floor(N/2) + 1;
    c1     = c0 - floor(nc/2);
    cidx   = c1 : (c1 + nc - 1);
    isC    = false(1, N);  isC(cidx) = true;
    rest   = find(~isC);
    pick   = rest(randperm(numel(rest), nTotal - nc));
    m1 = false(1, N);  m1(cidx) = true;  m1(pick) = true;
end

function styleAx(ax)
    set(ax, 'Color', 'k', 'XColor', 'w', 'YColor', 'w', 'GridColor', [0.6 0.6 0.6], ...
        'GridAlpha', 0.35, 'FontSize', 14, 'LineWidth', 1, 'Box', 'on');
    grid(ax, 'on');
end

function v = pct(x, p)
    s = sort(x(:));
    v = s(max(1, ceil(p/100 * numel(s))));
end

function c = bwr(n)
    h = floor(n/2);
    c = [linspace(0, 1, h)' linspace(0, 1, h)' ones(h, 1); ...
         ones(n-h, 1) linspace(1, 0, n-h)' linspace(1, 0, n-h)'];
end

function s = ternary(cond, a, b)
    if cond, s = a; else, s = b; end
end