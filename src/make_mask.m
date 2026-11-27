function [mask,line_mask] = make_mask(num_rows,num_cols,accel_factor,center_frac)
    target_total = round(num_cols/accel_factor); % defines how many total columns we want
    num_center = round(num_cols * center_frac); % how many are in fully sampled center

    % define center
    center_start = floor((num_cols - num_center) / 2) + 1;
    center_end = center_start + num_center - 1;

    % get probabilities for each non-center column
    num_outside = num_cols - num_center;
    prob_outside = (target_total - num_center) / num_outside;

    % get random columns and make sure we have our center
    line_mask = rand(1, num_cols) < prob_outside;
    line_mask(center_start:center_end) = true;

    mask = repmat(line_mask, num_rows, 1); % expand column vector into full mask
end
