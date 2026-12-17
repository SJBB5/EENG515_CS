this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir), this_dir = pwd; end
addpath(fullfile(fileparts(this_dir), 'src'));
addpath(fullfile(fileparts(this_dir), 'james'));

%% Experiment 1: Random vs Regular k-space undersampling
%  Compares zero-filled and CS (wavelet ISTA) reconstruction quality
%  under random and uniform column undersampling at the same accel factor.

% --- Parameters ---
file_idx    = 1;
slice_idx   = [];    % [] = middle slice
crop_size   = 320;
accel       = 4;     % acceleration factor (R)
center_frac = 0.08;  % fraction of center columns always sampled
seed        = 0;     % random seed for reproducibility
%lambda      = 0.001; % ISTA wavelet threshold
nIter       = 200;    % ISTA iterations
% ------------------

lambda_wavelet = 0.0001;
lambda_dct     = 0.01; % starting value; tune separately
nIter       = 200;

% load and prep
kspace_raw = double(load_mri_data(file_idx, slice_idx));
kspace_raw = kspace_raw.';
[img, k_full] = prep_slice(kspace_raw, crop_size);
[num_rows, num_cols] = size(k_full);

% --- Random undersampling ---
rng(seed);
[mask_rand, lm_rand] = make_mask(num_rows, num_cols, accel, center_frac);
y_rand  = k_full .* mask_rand;
zf_rand = ifft2c(y_rand);
cs_rand = reconstruct_wavelet_ista(y_rand, mask_rand, lambda_wavelet, nIter);

dct_rand = reconstruct_dct_ista(y_rand, mask_rand, lambda_dct, nIter);

% --- Regular undersampling ---
[mask_reg, lm_reg] = make_mask_regular(num_rows, num_cols, accel, center_frac);
y_reg  = k_full .* mask_reg;
zf_reg = ifft2c(y_reg);
cs_reg = reconstruct_wavelet_ista(y_reg, mask_reg, lambda_wavelet, nIter);

dct_reg  = reconstruct_dct_ista(y_reg,  mask_reg,  lambda_dct, nIter);

% --- Metrics ---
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

m_zf_rand = metrics(zf_rand, img);
m_cs_rand = metrics(cs_rand, img);
m_zf_reg  = metrics(zf_reg,  img);
m_cs_reg  = metrics(cs_reg,  img);
m_dct_rand = metrics(dct_rand, img);
m_dct_reg  = metrics(dct_reg, img);

fprintf('\n%-25s %6s %8s %6s\n', '', 'NMSE', 'PSNR(dB)', 'SSIM');
fprintf('%-25s %6.4f %8.2f %6.4f\n', 'Zero-filled (random)',   m_zf_rand.nmse, m_zf_rand.psnr, m_zf_rand.ssim);
fprintf('%-25s %6.4f %8.2f %6.4f\n', 'CS ISTA (random)',       m_cs_rand.nmse, m_cs_rand.psnr, m_cs_rand.ssim);
fprintf('%-25s %6.4f %8.2f %6.4f\n', 'DCT ISTA (random)',      m_dct_rand.nmse, m_dct_rand.psnr, m_dct_rand.ssim);
fprintf('%-25s %6.4f %8.2f %6.4f\n', 'Zero-filled (regular)',  m_zf_reg.nmse,  m_zf_reg.psnr,  m_zf_reg.ssim);
fprintf('%-25s %6.4f %8.2f %6.4f\n', 'CS ISTA (regular)',      m_cs_reg.nmse,  m_cs_reg.psnr,  m_cs_reg.ssim);
fprintf('%-25s %6.4f %8.2f %6.4f\n', 'DCT ISTA (regular)',      m_dct_reg.nmse,  m_dct_reg.psnr,  m_dct_reg.ssim);

% --- Plots ---
figure('Name', 'Exp 1: Random vs Regular Undersampling');

subplot(4,4,1); imshow(abs(img),[]); title('Ground Truth');
subplot(4,4,2); imshow(mask_rand,[]); title(sprintf('Random mask (R=%.1f)', num_cols/nnz(lm_rand)));
subplot(4,4,3); imshow(abs(zf_rand),[]); title('ZF random');
subplot(4,4,4); imshow(abs(cs_rand),[]); title('CS random');

subplot(4,4,5); imshow(abs(dct_rand),[]); title('DCT random');
subplot(4,4,6); imshow(abs(img),[]); title('Ground Truth');
subplot(4,4,7); imshow(mask_reg,[]); title(sprintf('Regular mask (R=%.1f)', num_cols/nnz(lm_reg)));
subplot(4,4,8); imshow(abs(zf_reg),[]); title('ZF regular');

subplot(4,4,9); imshow(abs(cs_reg),[]); title('CS regular');
subplot(4,4,10); imshow(abs(dct_reg),[]); title('DCT regular');

subplot(4,4,11); imshow(abs(zf_rand)-abs(img),[]); title('Error ZF random');
subplot(4,4,12); imshow(abs(cs_rand)-abs(img),[]); title('Error CS random');
subplot(4,4,13); imshow(abs(dct_rand)-abs(img),[]); title('Error DCT random');
subplot(4,4,14); imshow(abs(zf_reg)-abs(img),[]); title('Error ZF regular');
subplot(4,4,15); imshow(abs(cs_reg)-abs(img),[]); title('Error CS regular');
subplot(4,4,16); imshow(abs(dct_reg)-abs(img),[]); title('Error DCT regular');