% Olivia Franklin
% 2 December 2026

function x = reconstruct_tv(y, mask, lambda, nIter, tol)
% Use TV minimization technique to reconstruct MRI image from a series of
% measurements y using Chambolle-Pock
% Solve the minimization problem min_x  0.5*||x - y||^2 + lambda*TV(x)
%
% y      : complex centered k-space, with zeros at un-sampled locations
% mask   : sampling mask (M x N, maps data to k-sparse measurement)
% lambda : regularization weight
% nIter  : max number of iterations
% x      : reconstructed image

[M, N] = sz(mask);

for k = 1:30
    w  = adj(A(y));
    L2 = norm(w(:));
    if L2 == 0, error('A appears to be the zero operator.'); end
    y  = w / L2;
end

% Step sizes: tau*sigma*(||A||^2 + ||grad||^2) < 1, ||grad||^2 <= 8
L     = sqrt(1.05*L2 + 8);      % 5% margin on the estimate
tau   = 0.99 / (L*sqrt(ratio));
sigma = 0.99 * sqrt(ratio) / L;

x = adj(b);                     % zero-filled / back-projection start
if isReal, x = real(x); end
xbar = x;
q    = zeros(size(b));          % dual variable for the data term
px   = zeros(M, N);             % dual variables for the TV term
py   = zeros(M, N);

for k = 1:nIter
    % Dual update, data term
    q = (q + sigma*(A(xbar) - b)) / (1 + sigma);

    % Dual update, TV term: project onto |p| <= lambda
    [gx, gy] = grad(xbar);
    px = px + sigma*gx;
    py = py + sigma*gy;
    scale = max(1, sqrt(abs(px).^2 + abs(py).^2)/lambda);
    px = px ./ scale;
    py = py ./ scale;

    % Primal update
    x_prev = x;
    x = x - tau*(adj(q) - div(px, py));
    if isReal, x = real(x); end
    xbar = 2*x - x_prev;

    if k > 20 && info.change(k) < tol
        break
    end
end

end
