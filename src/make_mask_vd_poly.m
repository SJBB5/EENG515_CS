function [mask, line_mask] = make_mask_vd_poly(num_rows, num_cols, accel_factor, center_frac, poly_order)
% make_mask_vd_poly  Variable-density k-space column mask with polynomial probabilities.
%   Sampling probability falls off from DC as p(d) = (1 - d)^poly_order
%   where d is the normalized distance from center in [0, 1].
%
%   num_rows     - image rows (readout direction, fully sampled)
%   num_cols     - image columns (phase-encode direction, undersampled)
%   accel_factor - acceleration factor R
%   center_frac  - fraction of center columns always fully sampled
%   poly_order   - exponent controlling falloff steepness (default: 2)

if nargin < 5, poly_order = 2; end

target_total       = round(num_cols / accel_factor);
num_center         = round(num_cols * center_frac);
center_start       = floor((num_cols - num_center) / 2) + 1;
center_end         = center_start + num_center - 1;
num_outside_needed = max(0, target_total - num_center);

% Polynomial probability: decays from 1 at DC to 0 at the edges
k_center = (num_cols + 1) / 2;
col_idx  = 1:num_cols;
d = abs(col_idx - k_center) / (num_cols / 2);  % normalized distance in [0, 1]
p = max(0, (1 - d) .^ poly_order);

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
