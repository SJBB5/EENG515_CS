%% MRI Reconstruction Using Haar Wavelets and ISTA 
% Sophia Mimlitz, 11/18/26
% This function expects two inputs from the group: K and mask

function x = reconstruct_wavelet_ista(y, mask, lambda, nIter)
% y:        complex, centered k-space, zero-filled at missing locations
% mask:     logical array, true where a measurement was kept
% lambda:   wavelet threshold with the unit ISTA step used here

% Check for errors in function call
assert(ismatrix(y) && isequal(size(y), size(mask)), ...
    'y and mask must be 2D arrays of the same size.');
assert(all(mod(size(y), 4) == 0), ...
    'Two Haar levels require dimensions divisible by 4.');

% Rearrange and scale
scale = sqrt(numel(y));
F  = @(z) fftshift(fft2(ifftshift(z))) / scale;
FH = @(z) fftshift(ifft2(ifftshift(z))) * scale;

mask = logical(mask);
y = mask .* y;
x = FH(y);  % Start from the zero-filled reconstruction

% Shrink the magnitude of each coefficient while preserving its phase.
shrink = @(c) c .* max(0, 1 - lambda ./ max(abs(c), eps));

for k = 1:nIter
    % 1. Compare predicted and actual data at measured locations.
    residual = mask .* (F(x) - y);

    % 2. Bring that error back into the image and correct the estimate.
    z = x - FH(residual);

    % 3. Split each 2-by-2 block into one average and three details.
    a = z(1:2:end, 1:2:end);
    b = z(1:2:end, 2:2:end);
    c = z(2:2:end, 1:2:end);
    d = z(2:2:end, 2:2:end);

    avg = (a + b + c + d) / 2;
    h = shrink((a - b + c - d) / 2);
    v = shrink((a + b - c - d) / 2);
    q = shrink((a - b - c + d) / 2);

    % Second Haar level: split the first-level average into 2-by-2 blocks.
    a2 = avg(1:2:end, 1:2:end);
    b2 = avg(1:2:end, 2:2:end);
    c2 = avg(2:2:end, 1:2:end);
    d2 = avg(2:2:end, 2:2:end);

    avg2 = (a2 + b2 + c2 + d2) / 2;
    h2 = shrink((a2 - b2 + c2 - d2) / 2);
    v2 = shrink((a2 + b2 - c2 - d2) / 2);
    q2 = shrink((a2 - b2 - c2 + d2) / 2);

    % Undo level 2 to rebuild the first-level average.
    avg(1:2:end, 1:2:end) = (avg2 + h2 + v2 + q2) / 2;
    avg(1:2:end, 2:2:end) = (avg2 - h2 + v2 - q2) / 2;
    avg(2:2:end, 1:2:end) = (avg2 + h2 - v2 - q2) / 2;
    avg(2:2:end, 2:2:end) = (avg2 - h2 - v2 + q2) / 2;

    % 4. Turn the average and updated details back into pixels.
    x(1:2:end, 1:2:end) = (avg + h + v + q) / 2;
    x(1:2:end, 2:2:end) = (avg - h + v - q) / 2;
    x(2:2:end, 1:2:end) = (avg + h - v - q) / 2;
    x(2:2:end, 2:2:end) = (avg - h - v + q) / 2;
end
end
