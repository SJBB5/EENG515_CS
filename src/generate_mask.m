function [mask, lm] = generate_mask(mi, nr, nc, R, cf, vd_sigma, vd_poly)
% Dispatch to one of the four k-space sampling mask generators.
%
% mi      : mask index (1=Regular, 2=Uniform Random, 3=VD Gaussian, 4=VD Polynomial)
% nr, nc  : image dimensions (rows x cols)
% R       : acceleration factor
% cf      : fully-sampled center fraction
% vd_sigma: Gaussian sigma as fraction of num_cols (used when mi == 3)
% vd_poly : polynomial exponent (used when mi == 4)
%
% mask    : logical sampling mask
% lm      : sampled column indices
switch mi
    case 1, [mask, lm] = make_mask_regular(nr, nc, R, cf);
    case 2, [mask, lm] = make_mask(nr, nc, R, cf);
    case 3, [mask, lm] = make_mask_vd_gaussian(nr, nc, R, cf, vd_sigma);
    case 4, [mask, lm] = make_mask_vd_poly(nr, nc, R, cf, vd_poly);
end
end
