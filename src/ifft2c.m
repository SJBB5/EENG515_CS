function x = ifft2c(k)
    k = ifftshift(k);
    x = fftshift(ifft2(k)) * sqrt(numel(k)); % inverse 2D DFT and normalize
end
