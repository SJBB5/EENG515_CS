%% Experiment 3: Full comparison of zero-fill, wavelet ISTA and DCT ISTA
%  Extends Exp 1 (random vs regular undersampling) with:
%   1. NMSE / SSIM / ROI-NMSE / edge sharpness vs acceleration factor R
%   2. Many slices, paired differences vs zero-fill (mean +/- std, win count)
%   3. Relative k-space error vs k-space radius
%   4. Local SSIM, cartilage/joint ROI, edge-sharpness ratio
%   5. Shared-scale reconstructions, error maps, amplified (recon - ZF) maps, zoom
%   6. Sampling-mask point-spread functions (coherent vs incoherent aliasing)
%   +  Lambda tuning on ONE slice, evaluation on OTHER slices
%   +  Equivalent-acceleration (scan-time) table
%
%  Both masks are built here so they ALWAYS have the same number of columns.
%  Images are normalized so peak = 1, so lambda values here are in those units
%  (they will not match lambdas tuned on un-normalized data in earlier runs).
 
this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir), this_dir = pwd; end
addpath(fullfile(fileparts(this_dir), 'src'));
addpath(fullfile(fileparts(this_dir), 'james'));
 
%% ---------------- Parameters ----------------
file_idx         = 1;
crop_size        = 320;
center_frac      = 0.08;               % fraction of center columns always sampled
nIter            = 200;
R_list           = [2 3 4 6 8 10];     % requested acceleration factors
n_seeds          = 3;                  % random-mask seeds per (slice, R)
variable_density = false;              % true = denser sampling near center (random mask)
 
tune_slice       = 18;                 % lambda tuned here only
R_tune           = 4;
eval_slices      = [8 12 15 21 24 28]; % must not include tune_slice
demo_slice       = 21;                 % slice used for image / k-space / PSF figures
R_demo           = 6;
 
roi_rows         = 100:180;            % joint / cartilage region (adjust after viewing)
roi_cols         = 40:280;
 
nmse_target      = 0.08;               % quality target for equivalent-acceleration table
save_figs        = false;              % true = write PNGs to ./exp3_figs
% ---------------------------------------------
 
assert(~ismember(tune_slice, eval_slices), 'tune_slice must not be in eval_slices.');
 
methodNames = ["Zero-fill", "Wavelet ISTA", "DCT ISTA"];
patNames    = ["random", "regular"];
metricNames = ["NMSE", "SSIM", "ROI NMSE", "Edge sharpness ratio"];
colors      = [0.4 0.4 0.4; 0 0.45 0.74; 0.85 0.33 0.10];
lstyle      = {'-o', '--s'};
 
%% ---------------- 1. Tune lambda on one slice ----------------
fprintf('Tuning lambda on slice %d (R = %g, random mask)...\n', tune_slice, R_tune);
[img_t, k_t] = loadSlice(file_idx, tune_slice, crop_size);
ref_t = abs(img_t);
[nrow, ncol] = size(k_t);
 
rng(0);
m1_t   = makeMask1D(ncol, R_tune, center_frac, 'random', variable_density);
mask_t = repmat(m1_t, nrow, 1);
y_t    = k_t .* mask_t;
nmse_zf_t = sum((abs(ifft2c(y_t)) - ref_t).^2, 'all') / sum(ref_t.^2, 'all');
 
lam_wav = logspace(-6, -3, 7);
lam_dct = logspace(-6, -2, 9);
nm_w = zeros(size(lam_wav));
nm_d = zeros(size(lam_dct));
for i = 1:numel(lam_wav)
    x = reconstruct_wavelet_ista(y_t, mask_t, lam_wav(i), nIter);
    nm_w(i) = sum((abs(x) - ref_t).^2, 'all') / sum(ref_t.^2, 'all');
end
for i = 1:numel(lam_dct)
    x = reconstruct_dct_ista(y_t, mask_t, lam_dct(i), nIter);
    nm_d(i) = sum((abs(x) - ref_t).^2, 'all') / sum(ref_t.^2, 'all');
end
[best_w, iw] = min(nm_w);  lambda_wavelet = lam_wav(iw);
[best_d, id] = min(nm_d);  lambda_dct     = lam_dct(id);
fprintf('  Zero-fill NMSE %.5f | best wavelet lambda %g (NMSE %.5f) | best DCT lambda %g (NMSE %.5f)\n', ...
    nmse_zf_t, lambda_wavelet, best_w, lambda_dct, best_d);
if best_w >= nmse_zf_t, warning('Wavelet never beat zero-fill on the tuning slice; consider a finer lambda grid.'); end
if best_d >= nmse_zf_t, warning('DCT never beat zero-fill on the tuning slice; consider a finer lambda grid.'); end
 
figs = gobjects(0);
figs(end+1) = figure('Name', 'Lambda tuning', 'Position', [100 100 600 400]);
semilogx(lam_wav, nm_w, '-o', 'Color', colors(2,:), 'LineWidth', 1.5); hold on
semilogx(lam_dct, nm_d, '-s', 'Color', colors(3,:), 'LineWidth', 1.5);
yline(nmse_zf_t, '--', 'Zero-fill', 'Color', colors(1,:), 'LineWidth', 1.5);
xlabel('\lambda (image peak = 1)'); ylabel('NMSE'); grid on
legend('Wavelet ISTA', 'DCT ISTA', 'Location', 'best');
title(sprintf('\\lambda tuning, slice %d, R = %g, %d iterations', tune_slice, R_tune, nIter));
 
%% ---------------- 2. Main sweep: R x slices x patterns x methods ----------------
nR = numel(R_list);  nS = numel(eval_slices);
res   = nan(4, 3, 2, nR, nS);   % metric, method, pattern, R, slice
Rreal = ncol ./ round(ncol ./ R_list);
fprintf('\nRequested R: %s\nRealized R : %s\n', mat2str(R_list), mat2str(round(Rreal, 2)));
 
t0 = tic;
for iS = 1:nS
    [img, k_full] = loadSlice(file_idx, eval_slices(iS), crop_size);
    ref = abs(img);
    [nrow, ncol] = size(k_full);
    roi = false(nrow, ncol);
    roi(roi_rows(roi_rows <= nrow), roi_cols(roi_cols <= ncol)) = true;
 
    for iR = 1:nR
        for p = 1:2
            if p == 1, seeds = 1:n_seeds; else, seeds = 1; end
            acc = zeros(4, 3, numel(seeds));
            for sd = 1:numel(seeds)
                rng(seeds(sd));
                m1   = makeMask1D(ncol, R_list(iR), center_frac, char(patNames(p)), variable_density);
                mask = repmat(m1, nrow, 1);
                rec  = runAll(k_full, mask, lambda_wavelet, lambda_dct, nIter);
                for m = 1:3
                    acc(:, m, sd) = computeMetrics(rec{m}, ref, roi);
                end
            end
            res(:, :, p, iR, iS) = mean(acc, 3);
        end
        fprintf('  slice %d (%d/%d), R = %g done  [%.0f s]\n', eval_slices(iS), iS, nS, R_list(iR), toc(t0));
    end
end
 
%% ---------------- 3. Metrics vs acceleration (mean +/- std over slices) ----------------
figs(end+1) = figure('Name', 'Metrics vs acceleration', 'Position', [100 100 1000 750]);
tl = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:4
    ax = nexttile; hold(ax, 'on'); grid(ax, 'on');
    h = gobjects(3, 2);
    for p = 1:2
        for m = 1:3
            v  = reshape(res(k, m, p, :, :), nR, nS);
            h(m, p) = errorbar(ax, Rreal, mean(v, 2), std(v, 0, 2), lstyle{p}, ...
                'Color', colors(m, :), 'LineWidth', 1.3, 'CapSize', 4);
        end
    end
    xlabel(ax, 'Realized acceleration R'); ylabel(ax, metricNames(k)); title(ax, metricNames(k));
    if k == 4, yline(ax, 1, ':k'); end
    if k == 1
        names = strings(3, 2);
        for p = 1:2, for m = 1:3, names(m, p) = methodNames(m) + " (" + patNames(p) + ")"; end, end
        legend(ax, h(:), names(:), 'Location', 'northwest', 'FontSize', 7);
    end
end
title(tl, sprintf('Mean \\pm std over %d slices (random masks also averaged over %d seeds)', nS, n_seeds));
 
%% ---------------- 4. Paired differences vs zero-fill ----------------
figs(end+1) = figure('Name', 'Paired differences vs zero-fill', 'Position', [100 100 1000 400]);
tl = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
diffLabels = ["NMSE difference (method - zero-fill, negative = better)", ...
              "SSIM difference (method - zero-fill, positive = better)"];
for k = 1:2
    ax = nexttile; hold(ax, 'on'); grid(ax, 'on');
    for p = 1:2
        for m = 2:3
            d = reshape(res(k, m, p, :, :) - res(k, 1, p, :, :), nR, nS);
            errorbar(ax, Rreal, mean(d, 2), std(d, 0, 2), lstyle{p}, ...
                'Color', colors(m, :), 'LineWidth', 1.3, 'CapSize', 4, ...
                'DisplayName', methodNames(m) + " (" + patNames(p) + ")");
        end
    end
    yline(ax, 0, 'k'); xlabel(ax, 'Realized acceleration R'); ylabel(ax, 'Per-slice difference');
    title(ax, diffLabels(k), 'FontSize', 9);
    if k == 1, legend(ax, 'Location', 'best', 'FontSize', 7); end
end
 
fprintf('\n=== Paired NMSE difference vs zero-fill (mean +/- std over %d slices; wins = slices where method has lower NMSE) ===\n', nS);
fprintf('%-9s %-13s %6s %12s %16s %6s\n', 'Pattern', 'Method', 'R', 'mean diff', 'std', 'wins');
for p = 1:2
    for m = 2:3
        for iR = 1:nR
            d = reshape(res(1, m, p, iR, :) - res(1, 1, p, iR, :), 1, nS);
            fprintf('%-9s %-13s %6.2f %12.5f %16.5f %3d/%d\n', patNames(p), methodNames(m), ...
                Rreal(iR), mean(d), std(d), sum(d < 0), nS);
        end
    end
end
 
%% ---------------- 5. Demo slice: reconstructions at R_demo ----------------
[img, k_full] = loadSlice(file_idx, demo_slice, crop_size);
ref = abs(img);
[nrow, ncol] = size(k_full);
roi = false(nrow, ncol);
roi(roi_rows(roi_rows <= nrow), roi_cols(roi_cols <= ncol)) = true;
 
rng(1);
m1_demo{1} = makeMask1D(ncol, R_demo, center_frac, 'random',  variable_density);
m1_demo{2} = makeMask1D(ncol, R_demo, center_frac, 'regular', variable_density);
assert(nnz(m1_demo{1}) == nnz(m1_demo{2}), 'Masks must have equal column counts.');
Rdemo_real = ncol / nnz(m1_demo{1});
 
recD = cell(1, 2);
for p = 1:2
    recD{p} = runAll(k_full, repmat(m1_demo{p}, nrow, 1), lambda_wavelet, lambda_dct, nIter);
end
 
% Shared display scales
errs = []; diffs = [];
for p = 1:2
    errs(end+1) = pct(abs(abs(recD{p}{1}) - ref), 99.5);
    for m = 2:3
        diffs(end+1) = pct(abs(abs(recD{p}{m}) - abs(recD{p}{1})), 99.5);
    end
end
elim = max(errs);  dlim = max(diffs);
gmap = gray(256);  bmap = bwr(256);
 
figs(end+1) = figure('Name', 'Reconstructions, errors, differences', 'Position', [50 50 900 1100]);
tl = tiledlayout(6, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
for p = 1:2
    % Row A: reconstructions (shared [0 1] scale)
    show(ref, [0 1], gmap, 'Reference');
    rectangle('Position', [roi_cols(1) roi_rows(1) numel(roi_cols) numel(roi_rows)], 'EdgeColor', 'y');
    for m = 1:3, show(abs(recD{p}{m}), [0 1], gmap, sprintf('%s (%s)', methodNames(m), patNames(p))); end
    % Row B: signed error vs reference (shared symmetric scale)
    show(repmat(m1_demo{p}, nrow, 1), [0 1], gmap, sprintf('%s mask, R=%.1f', patNames(p), Rdemo_real));
    for m = 1:3, show(abs(recD{p}{m}) - ref, [-elim elim], bmap, sprintf('Error, %s (\\pm%.3g)', methodNames(m), elim)); end
    % Row C: amplified difference vs zero-fill
    nexttile; axis off;
    nexttile; axis off; title('(ZF vs itself = 0)', 'FontSize', 8);
    for m = 2:3, show(abs(recD{p}{m}) - abs(recD{p}{1}), [-dlim dlim], bmap, sprintf('%s - ZF (\\pm%.3g)', methodNames(m), dlim)); end
end
title(tl, sprintf('Slice %d, requested R = %g, realized R = %.2f', demo_slice, R_demo, Rdemo_real));
 
% Zoomed ROI
figs(end+1) = figure('Name', 'Zoomed ROI', 'Position', [50 50 1000 500]);
tl = tiledlayout(2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
rr = roi_rows(roi_rows <= nrow);  cc = roi_cols(roi_cols <= ncol);
for p = 1:2
    show(ref(rr, cc), [0 1], gmap, 'Reference');
    for m = 1:3, show(abs(recD{p}{m}(rr, cc)), [0 1], gmap, sprintf('%s (%s)', methodNames(m), patNames(p))); end
end
title(tl, 'Zoom on joint / cartilage ROI (same display scale)');
 
%% ---------------- 6. Relative k-space error vs radius ----------------
figs(end+1) = figure('Name', 'K-space error vs radius', 'Position', [100 100 1000 400]);
tl = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for p = 1:2
    ax = nexttile; hold(ax, 'on'); grid(ax, 'on');
    for m = 1:3
        [rc, relErr] = radialError(fft2c(recD{p}{m}), k_full, 4);
        semilogy(ax, rc, relErr, '-', 'Color', colors(m, :), 'LineWidth', 1.5, 'DisplayName', methodNames(m));
    end
    set(ax, 'YScale', 'log');
    xlabel(ax, 'k-space radius (pixels from DC)'); ylabel(ax, 'Error energy / reference energy in band');
    title(ax, sprintf('%s, R = %.1f', patNames(p), Rdemo_real));
    legend(ax, 'Location', 'northwest');
end
title(tl, 'Where does the error live? (lower = better recovery of that frequency band)');
 
%% ---------------- 7. Masks and point-spread functions ----------------
figs(end+1) = figure('Name', 'Masks and PSF', 'Position', [100 100 1000 700]);
tl = tiledlayout(2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
show(log(1 + abs(k_full)), [0 max(log(1 + abs(k_full(:))))], gmap, 'log |k-space| (DC should be centered)');
show(repmat(m1_demo{1}, nrow, 1), [0 1], gmap, sprintf('Random mask (%d columns)', nnz(m1_demo{1})));
show(repmat(m1_demo{2}, nrow, 1), [0 1], gmap, sprintf('Regular mask (%d columns)', nnz(m1_demo{2})));
ax = nexttile([1 3]); hold(ax, 'on'); grid(ax, 'on');
xpix = (1:ncol) - (floor(ncol/2) + 1);
for p = 1:2
    psf = abs(fftshift(ifft(ifftshift(double(m1_demo{p}(:))))));
    psf = psf / max(psf);
    plot(ax, xpix, 20*log10(psf + eps), 'LineWidth', 1.2, 'DisplayName', char(patNames(p)));
end
ylim(ax, [-80 5]); xlabel(ax, 'Image-domain position (pixels from center)'); ylabel(ax, 'PSF magnitude (dB)');
title(ax, 'Point-spread function of the 1D sampling mask: regular = discrete ghost peaks, random = noise-like floor');
legend(ax, 'Location', 'northeast');
 
%% ---------------- 8. Equivalent acceleration (scan-time) table ----------------
fprintf('\n=== Equivalent acceleration at mean NMSE <= %.3f ===\n', nmse_target);
fprintf('%-9s %-13s %10s %14s %14s\n', 'Pattern', 'Method', 'R_max', 'vs zero-fill', 'scan time');
for p = 1:2
    Rmax = nan(1, 3);
    for m = 1:3
        mu = mean(reshape(res(1, m, p, :, :), nR, nS), 2);
        Rmax(m) = rmaxAt(Rreal(:), mu(:), nmse_target);
    end
    for m = 1:3
        if isnan(Rmax(m))
            fprintf('%-9s %-13s %10s %14s %14s\n', patNames(p), methodNames(m), 'n/a', 'n/a', 'n/a');
        else
            fprintf('%-9s %-13s %10.2f %13.2fx %13.0f%%\n', patNames(p), methodNames(m), ...
                Rmax(m), Rmax(m) / Rmax(1), 100 / Rmax(m));
        end
    end
end
fprintf(['n/a = target outside the swept NMSE range; adjust nmse_target or R_list.\n' ...
         'Scan time = % of fully sampled time, assuming time ~ number of phase-encode lines.\n']);
 
%% ---------------- Save figures ----------------
if save_figs
    out_dir = fullfile(this_dir, 'exp3_figs');
    if ~exist(out_dir, 'dir'), mkdir(out_dir); end
    for i = 1:numel(figs)
        name = regexprep(get(figs(i), 'Name'), '[^\w]+', '_');
        exportgraphics(figs(i), fullfile(out_dir, [name '.png']), 'Resolution', 200);
    end
    fprintf('Figures saved to %s\n', out_dir);
end

% Run after exp3_full_comparison.m (needs res, Rreal, nS in the workspace)
Rpick = [4 8];                                  % requested R values to show
[~, iR] = min(abs(R_list(:) - Rpick), [], 1);   % column index per pick
fprintf('%-14s', 'Method');  fprintf('R=%-8.1f', Rreal(iR));  fprintf('\n');
for m = 1:3
    fprintf('%-14s', methodNames(m));
    for j = 1:numel(iR)
        v = reshape(res(1, m, 1, iR(j), :), 1, nS);   % NMSE, random mask, all slices
        fprintf('%.4f±%.4f ', mean(v), std(v));
    end
    fprintf('\n');
end
 
%% ======================= Local functions =======================
function [img, k_full] = loadSlice(file_idx, s, crop)
    k_raw = double(load_mri_data(file_idx, s));
    [img, k_full] = prep_slice(k_raw.', crop);
    sc = max(abs(img(:)));           % normalize so image peak = 1
    img = img / sc;  k_full = k_full / sc;
end
 
function m1 = makeMask1D(N, R, center_frac, pattern, vd)
    % 1 x N logical column mask with EXACTLY round(N/R) columns, centered band fully sampled.
    nTotal = round(N / R);
    nc     = round(center_frac * N);
    assert(nTotal > nc, 'R = %g leaves no columns outside the center band; lower center_frac or R.', R);
    c0   = floor(N/2) + 1;                         % DC column (centered FFT convention)
    c1   = c0 - floor(nc/2);
    cidx = c1 : (c1 + nc - 1);
    isC  = false(1, N);  isC(cidx) = true;
    rest = find(~isC);
    nRest = nTotal - nc;
    switch pattern
        case 'random'
            if vd
                w    = (1 - abs(rest - c0) / (N/2)).^3 + 1e-3;
                keys = rand(size(rest)) .^ (1 ./ w);   % weighted sampling w/o replacement
                [~, o] = sort(keys, 'descend');
                pick = rest(o(1:nRest));
            else
                pick = rest(randperm(numel(rest), nRest));
            end
        case 'regular'
            pick = rest(unique(round(linspace(1, numel(rest), nRest))));
        otherwise
            error('Unknown pattern %s', pattern);
    end
    m1 = false(1, N);  m1(cidx) = true;  m1(pick) = true;
    assert(nnz(m1) == nTotal, 'Mask column count mismatch.');
end
 
function rec = runAll(k_full, mask, lam_w, lam_d, nIter)
    y = k_full .* mask;
    rec = cell(1, 3);
    rec{1} = ifft2c(y);
    rec{2} = reconstruct_wavelet_ista(y, mask, lam_w, nIter);
    rec{3} = reconstruct_dct_ista(y, mask, lam_d, nIter);
end
 
function m = computeMetrics(rec, ref, roi)
    % ref must be abs(image) normalized to peak 1. Returns [NMSE; SSIM; ROI NMSE; edge ratio].
    a = abs(rec);
    e = a - ref;
    m = zeros(4, 1);
    m(1) = sum(e(:).^2) / sum(ref(:).^2);
    m(2) = ssim(a, ref, 'DynamicRange', 1);              % standard local SSIM
    m(3) = sum(e(roi).^2) / sum(ref(roi).^2);
    [gx, gy] = gradient(a);    ga = hypot(gx, gy);
    [rx, ry] = gradient(ref);  gr = hypot(rx, ry);
    m(4) = mean(ga(roi)) / mean(gr(roi));                 % 1 = same edge strength as reference
end
 
function [rc, relErr] = radialError(Krec, Kref, binw)
    [nr, nc] = size(Kref);
    [X, Y] = meshgrid(1:nc, 1:nr);
    r = hypot(X - (floor(nc/2) + 1), Y - (floor(nr/2) + 1));
    b = floor(r / binw) + 1;
    nb = max(b(:));
    e = accumarray(b(:), abs(Krec(:) - Kref(:)).^2, [nb 1]);
    s = accumarray(b(:), abs(Kref(:)).^2, [nb 1]);
    relErr = e ./ s;
    rc = ((0:nb-1) + 0.5) * binw;
end
 
function Rm = rmaxAt(R, y, target)
    % Largest R at which the (interpolated) mean metric stays at or below target.
    [ys, ix] = sort(y);  Rs = R(ix);
    [ys, iu] = unique(ys);  Rs = Rs(iu);
    if numel(ys) < 2 || target < ys(1) || target > ys(end)
        Rm = NaN;
    else
        Rm = interp1(ys, Rs, target, 'linear');
    end
end
 
function show(I, clim, cmap, ttl)
    ax = nexttile;
    imagesc(ax, I, clim);
    axis(ax, 'image', 'off');
    colormap(ax, cmap);
    title(ax, ttl, 'FontSize', 8);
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