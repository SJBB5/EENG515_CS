addpath(fullfile(fileparts(mfilename('fullpath')), 'src'));

%% Simple file to just load data and compute error on simple reconstruction after dropping k space columns. 

% load a slice
kspace_raw = double(load_mri_data());
kspace_raw = kspace_raw.'; % get dimensions right

% find our ground truth
[img, k_full] = prep_slice(kspace_raw,320);

% undersample and reconstruct
[zf, y, mask, info] = zero_filled_baseline(k_full, 4, 0.08,0);
fprintf('Requested R = 4, realized R = %.2f (%d columns)\n',info.actual_accel, info.num_sampled_cols);

% error metrics (compare magnitudes)
a = abs(zf);   b = abs(img);
peak    = max(b(:));
nmse    = norm(a - b, 'fro')^2 / norm(b, 'fro')^2;
psnr_db = 10 * log10(peak^2 / mean((a(:) - b(:)).^2));
mu_a = mean(a(:)); mu_b = mean(b(:));
sig_a = var(a(:)); sig_b = var(b(:));
sig_ab = mean((a(:)-mu_a).*(b(:)-mu_b));
C1 = (0.01*peak)^2; C2 = (0.03*peak)^2;
ssim_v = (2*mu_a*mu_b + C1)*(2*sig_ab + C2) / ((mu_a^2 + mu_b^2 + C1)*(sig_a + sig_b + C2));
fprintf('Zero-filled: NMSE = %.4f, PSNR = %.2f dB, SSIM = %.4f\n',nmse, psnr_db, ssim_v);

% graphs
figure;
subplot(2,2,1); imshow(abs(img), []);
title('Ground truth |x|');
subplot(2,2,2); imshow(mask, []);
title('Sampling mask M');
subplot(2,2,3); imshow(abs(zf), []);
title('Zero-filled |A^H y|');
subplot(2,2,4); imshow(abs(zf) - abs(img), []);
title('Error (zero-filled - truth)');
