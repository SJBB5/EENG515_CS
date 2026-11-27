function k = fft2c(x)
    x = ifftshift(x); % move image center (low frequency) to [1,1]
    k = fftshift(fft2(x)) / sqrt(numel(x)); % take 2D DFT and normalize
end
