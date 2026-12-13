this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir), this_dir = pwd; end
addpath(fullfile(fileparts(this_dir), 'src'));

%% Experiment 1: Random vs Regular k-space undersampling
%  Compares zero-filled and CS (wavelet ISTA) reconstruction quality
%  under random and uniform column undersampling at the same accel factor.
%  Runs on both knee and brain datasets and saves figures as PNGs.

% --- Parameters ---
slice_idx   = [];    % [] = middle slice
crop_size   = 320;
accel       = 4;     % acceleration factor (R)
center_frac = 0.08;  % fraction of center columns always sampled
seed        = 0;     % random seed for reproducibility
lambda      = 0.0001; % ISTA wavelet threshold
nIter       = 200;    % ISTA iterations
datasets    = {'knee', 'brain'};
% ------------------

fig_dir = fullfile(fileparts(this_dir), 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

for di = 1:numel(datasets)
    ds = datasets{di};
    fprintf('\n=== Dataset: %s ===\n', upper(ds));

    % Load and prep
    kspace_raw = double(load_mri_data(1, slice_idx, false, ds));
    kspace_raw = kspace_raw.';
    [img, k_full] = prep_slice(kspace_raw, crop_size);
    [num_rows, num_cols] = size(k_full);

    % Random undersampling
    rng(seed);
    [mask_rand, lm_rand] = make_mask(num_rows, num_cols, accel, center_frac);
    y_rand  = k_full .* mask_rand;
    zf_rand = ifft2c(y_rand);
    cs_rand = reconstruct_wavelet_ista(y_rand, mask_rand, lambda, nIter);

    % Regular undersampling
    [mask_reg, lm_reg] = make_mask_regular(num_rows, num_cols, accel, center_frac);
    y_reg  = k_full .* mask_reg;
    zf_reg = ifft2c(y_reg);
    cs_reg = reconstruct_wavelet_ista(y_reg, mask_reg, lambda, nIter);

    % Metrics
    m_zf_rand = metrics(zf_rand, img);
    m_cs_rand = metrics(cs_rand, img);
    m_zf_reg  = metrics(zf_reg,  img);
    m_cs_reg  = metrics(cs_reg,  img);

    fprintf('%-25s %6s %8s %6s\n', '', 'NMSE', 'PSNR(dB)', 'SSIM');
    fprintf('%-25s %6.4f %8.2f %6.4f\n', 'Zero-filled (random)',  m_zf_rand.nmse, m_zf_rand.psnr, m_zf_rand.ssim);
    fprintf('%-25s %6.4f %8.2f %6.4f\n', 'CS ISTA (random)',      m_cs_rand.nmse, m_cs_rand.psnr, m_cs_rand.ssim);
    fprintf('%-25s %6.4f %8.2f %6.4f\n', 'Zero-filled (regular)', m_zf_reg.nmse,  m_zf_reg.psnr,  m_zf_reg.ssim);
    fprintf('%-25s %6.4f %8.2f %6.4f\n', 'CS ISTA (regular)',     m_cs_reg.nmse,  m_cs_reg.psnr,  m_cs_reg.ssim);

    % Save figure: k-space masks | ground truth | CS reconstructions
    fig = figure('Visible', 'off', 'Position', [0 0 1400 700]);

    subplot(2,3,1); imshow(mask_rand, []);
        title(sprintf('Random Mask  (R=%.1f)', num_cols / nnz(lm_rand)));
    subplot(2,3,2); imshow(abs(img), []);
        title('Ground Truth');
    subplot(2,3,3); imshow(abs(cs_rand), []);
        title(sprintf('CS ISTA Random\nNMSE=%.4f  PSNR=%.1f dB', m_cs_rand.nmse, m_cs_rand.psnr));

    subplot(2,3,4); imshow(mask_reg, []);
        title(sprintf('Regular Mask  (R=%.1f)', num_cols / nnz(lm_reg)));
    subplot(2,3,5); imshow(abs(img), []);
        title('Ground Truth');
    subplot(2,3,6); imshow(abs(cs_reg), []);
        title(sprintf('CS ISTA Regular\nNMSE=%.4f  PSNR=%.1f dB', m_cs_reg.nmse, m_cs_reg.psnr));

    sgtitle(sprintf('Exp 1: Random vs Regular Undersampling  —  %s', upper(ds)), ...
        'FontSize', 14, 'FontWeight', 'bold');

    out_path = fullfile(fig_dir, sprintf('exp1_%s.png', ds));
    exportgraphics(fig, out_path, 'Resolution', 150);
    close(fig);
    fprintf('Saved: %s\n', out_path);
end

function m = metrics(a, b)
    peak   = max(b(:));
    a = abs(a); b = abs(b);
    m.nmse = norm(a-b,'fro')^2 / norm(b,'fro')^2;
    m.psnr = 10*log10(peak^2 / mean((a(:)-b(:)).^2));
    mu_a = mean(a(:)); mu_b = mean(b(:));
    sig_ab = mean((a(:)-mu_a).*(b(:)-mu_b));
    C1 = (0.01*peak)^2; C2 = (0.03*peak)^2;
    m.ssim = (2*mu_a*mu_b+C1)*(2*sig_ab+C2) / ...
             ((mu_a^2+mu_b^2+C1)*(var(a(:))+var(b(:))+C2));
end
