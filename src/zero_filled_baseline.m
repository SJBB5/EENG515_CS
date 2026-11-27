function [zf, y, mask, info] = zero_filled_baseline(k_full, accel, center_frac,seed)

    [num_rows,num_cols] = size(k_full);

    if nargin >= 4 && ~isempty(seed)
        rng(seed);          % reset the random generator so the mask is repeatable
    end

    [mask,line_mask] = make_mask(num_rows,num_cols,accel,center_frac); % build our sampling mask
    y = k_full .* mask; % retain sampled k-space measurements
    zf = ifft2c(y); % reconstruct zero-filled image

    % reporitng
    info.num_sampled_cols = nnz(line_mask);
    info.actual_accel = num_cols / nnz(line_mask);
    info.sampled_fraction = nnz(line_mask) / num_cols;
end
