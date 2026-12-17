function x = reconstruct_dct_ista(y, mask, lambda, nIter)
%   x = reconstruct_dct_ista(y, mask, lambda, nIter) uses the same
%   inputs and complex image output as reconstruct_wavelet_ista.
%
%   y      - complex centered k-space, with zeros at unsampled locations
%   mask   - logical sampling mask
%   lambda - nonnegative DCT coefficient threshold
%   nIter  - nonnegative integer iteration count

assert(ismatrix(y) && isequal(size(y), size(mask)),'y and mask must be 2D arrays of the same size.');
assert(isscalar(lambda) && isreal(lambda) && lambda >= 0,'lambda must be a nonnegative real scalar.');
assert(isscalar(nIter) && isreal(nIter) && nIter >= 0 && nIter == floor(nIter),'nIter must be a nonnegative integer.');

scale = sqrt(numel(y));
F = @(z) fftshift(fft2(ifftshift(z))) / scale;
FH = @(z) fftshift(ifft2(ifftshift(z))) * scale;

mask = logical(mask);
y = mask .* y;
x = FH(y);

shrink = @(c) c .* max(0, 1 - lambda ./ max(abs(c), eps));

for k = 1:nIter
    residual = mask .* (F(x) - y);
    z = x - FH(residual);
    x = idct2_complex(shrink(dct2_complex(z)));
end
end

function c = dct2_complex(x)
c = dct2(real(x)) + 1i * dct2(imag(x));
end

function x = idct2_complex(c)
x = idct2(real(c)) + 1i * idct2(imag(c));
end
