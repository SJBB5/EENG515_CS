% Olivia Franklin
% 2 December 2026
% Completed 15 December 2026: operators, step sizes and stopping test filled in

function [x, info] = reconstruct_tv(y, mask, lambda, nIter, tol)
% Use TV minimization to reconstruct an MRI image from undersampled k-space
% measurements y, using the Chambolle-Pock primal-dual algorithm.
% Solves  min_x  0.5*||A(x) - y||^2 + lambda*TV(x),  A = mask .* centered 2D FFT
%
% y      : complex centered k-space, with zeros at un-sampled locations
% mask   : sampling mask, same size as y
% lambda : nonnegative regularization weight
% nIter  : max number of iterations
% tol    : stop when the relative change in x falls below tol (default 0 = never)
%
% x           : reconstructed complex image
% info.change : relative change in x at each iteration
% info.nIter  : iterations actually run

if nargin < 5, tol = 0; end
assert(ismatrix(y) && isequal(size(y), size(mask)), ...
    'y and mask must be 2D arrays of the same size.');
assert(isscalar(lambda) && isreal(lambda) && lambda >= 0, ...
    'lambda must be a nonnegative real scalar.');

[M, N] = size(mask);
mask   = logical(mask);
b      = mask .* y;

% Forward operator and adjoint (same centered unitary FFT as the ISTA functions)
scale = sqrt(numel(y));
A   = @(z) mask .* (fftshift(fft2(ifftshift(z))) / scale);
adj = @(k) fftshift(ifft2(ifftshift(mask .* k))) * scale;

% Step sizes: tau*sigma*(||A||^2 + ||grad||^2) < 1, with ||grad||^2 <= 8.
% The FFT is unitary and the mask is 0/1, so ||A||^2 = 1 exactly and no power
% iteration is needed. ratio = sigma/tau only affects convergence speed.
ratio = 0.03;
L     = sqrt(1 + 8);
tau   = 0.99 / (L*sqrt(ratio));
sigma = 0.99 * sqrt(ratio) / L;

x    = adj(b);                  % zero-filled start
xbar = x;
q    = zeros(M, N);             % dual variable for the data term
px   = zeros(M, N);             % dual variables for the TV term
py   = zeros(M, N);
info.change = zeros(1, nIter);
info.nIter  = nIter;

for k = 1:nIter
    % Dual update, data term
    q = (q + sigma*(A(xbar) - b)) / (1 + sigma);

    % Dual update, TV term: project onto |p| <= lambda
    [gx, gy] = grad(xbar);
    px = px + sigma*gx;
    py = py + sigma*gy;
    shrink = min(1, lambda ./ max(sqrt(abs(px).^2 + abs(py).^2), eps));
    px = px .* shrink;
    py = py .* shrink;

    % Primal update
    x_prev = x;
    x = x - tau*(adj(q) - div(px, py));
    xbar = 2*x - x_prev;

    info.change(k) = norm(x - x_prev, 'fro') / max(norm(x_prev, 'fro'), eps);
    if k > 20 && info.change(k) < tol
        info.nIter  = k;
        info.change = info.change(1:k);
        break
    end
end
end

function [gx, gy] = grad(x)
% Forward differences, zero at the last column / row
gx = [diff(x, 1, 2), zeros(size(x, 1), 1)];
gy = [diff(x, 1, 1); zeros(1, size(x, 2))];
end

function d = div(px, py)
% Divergence, the negative adjoint of grad
d = [px(:, 1), diff(px(:, 1:end-1), 1, 2), -px(:, end-1)] + ...
    [py(1, :); diff(py(1:end-1, :), 1, 1); -py(end-1, :)];
end