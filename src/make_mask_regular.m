function [mask, line_mask] = make_mask_regular(num_rows, num_cols, accel_factor, center_frac)
    target_total  = round(num_cols / accel_factor);
    num_center    = round(num_cols * center_frac);

    % define center
    center_start = floor((num_cols - num_center) / 2) + 1;
    center_end   = center_start + num_center - 1;

    % evenly space the remaining samples outside the center
    outside_idx        = [1:center_start-1, center_end+1:num_cols];
    num_outside_needed = target_total - num_center;

    line_mask = false(1, num_cols);
    if num_outside_needed > 0 && ~isempty(outside_idx)
        step     = length(outside_idx) / num_outside_needed;
        selected = unique(min(round((0.5:num_outside_needed) * step), length(outside_idx)));
        line_mask(outside_idx(selected)) = true;
    end
    line_mask(center_start:center_end) = true;

    mask = repmat(line_mask, num_rows, 1);
end
