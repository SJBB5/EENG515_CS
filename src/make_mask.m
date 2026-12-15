function [mask,line_mask] = make_mask(num_rows,num_cols,accel_factor,center_frac)
    target_total = round(num_cols/accel_factor); % defines how many total columns we want
    num_center = round(num_cols * center_frac); % how many are in fully sampled center

    % define center
    center_start = floor((num_cols - num_center) / 2) + 1;
    center_end = center_start + num_center - 1;

    % get probabilities for each non-center column
    num_outside          = num_cols - num_center;
    num_outside_needed   = max(0, target_total - num_center);
    prob_outside         = num_outside_needed / max(1, num_outside);

    % get random columns and make sure we have our center
    line_mask = rand(1, num_cols) < prob_outside;
    line_mask(center_start:center_end) = true;

    % enforce exact column count
    line_mask = enforce_count(line_mask, center_start, center_end, num_outside_needed);

    mask = repmat(line_mask, num_rows, 1); % expand column vector into full mask
end

function line_mask = enforce_count(line_mask, center_start, center_end, num_outside_needed)
    outside_idx = [1:center_start-1, center_end+1:numel(line_mask)];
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
end
