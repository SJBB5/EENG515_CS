function [img,k_full,scale] = prep_slice(k_raw, crop_size)
    img_full = ifft2c(k_raw); % get from k space to image space
    [num_rows, num_cols] = size(img_full); % find image size
    % crop image
    rowStart = floor((num_rows - crop_size) / 2) + 1;
    colStart = floor((num_cols - crop_size) / 2) + 1;
    img = img_full(rowStart:rowStart + crop_size - 1, colStart:colStart + crop_size - 1);

    scale = max(abs(img(:))); % find highest intensity
    img = img / scale; % normalize image intensity
    k_full = fft2c(img); % retain full-resolution k-space
end
