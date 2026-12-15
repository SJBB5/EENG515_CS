function [mask, line_mask] = make_mask_vd_gaussian(num_rows, num_cols, accel_factor, center_frac, sigma_frac)
% make_mask_vd_gaussian  Variable-density k-space column mask with Gaussian probabilities.
%   Columns near DC are sampled with higher probability than outer columns.
%
%   num_rows     - image rows (readout direction, fully sampled)
%   num_cols     - image columns (phase-encode direction, undersampled)
%   accel_factor - acceleration factor R
%   center_frac  - fraction of center columns always fully sampled
%   sigma_frac   - Gaussian std dev as fraction of num_cols (default: 0.1)

if nargin < 5, sigma_frac = 0.1; end

target_total       = round(num_cols / accel_factor);
num_center         = round(num_cols * center_frac);
center_start       = floor((num_cols - num_center) / 2) + 1;
center_end         = center_start + num_center - 1;
num_outside_needed = max(0, target_total - num_center);

% Gaussian probability centered at DC
k_center = (num_cols + 1) / 2;
sigma    = sigma_frac * num_cols;
col_idx  = 1:num_cols;
p = exp(-((col_idx - k_center).^2) / (2 * sigma^2));

% Remove center block (already fully sampled)
p(center_start:center_end) = 0;

% Normalize so expected outside samples = num_outside_needed, then clip
p_sum = sum(p);
if p_sum > 0
    p = p / p_sum * num_outside_needed;
end
p = min(p, 1);

line_mask = rand(1, num_cols) < p;
line_mask(center_start:center_end) = true;

% enforce exact column count
outside_idx = [1:center_start-1, center_end+1:num_cols];
sampled     = outside_idx(line_mask(outside_idx));
n_got       = numel(sampled);
if n_got > num_outside_needed
    drop = sampled(randperm(n_got, n_got - num_outside_needed));
    line_mask(drop) = false;
elseif n_got < num_outside_needed
    unsampled = outside_idx(~line_mask(outside_idx));
    add = unsampled(randperm(numel(unsampled), num_outside_needed - n_got));
    line_mask(add) = true;
end

mask = repmat(line_mask, num_rows, 1);
end
