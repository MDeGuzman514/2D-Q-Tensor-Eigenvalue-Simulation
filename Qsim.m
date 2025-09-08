clc;

n = 101;   % number of points
N = 1001;   % number of time points
x = linspace(0, 2*pi, n);
t = linspace(0, 0.5, N);
[X, T] = meshgrid(x, t);   % column: x    row: t
dx = (x(end) - x(1))/(n-1);   % change in x
dt = (t(end) - t(1))/(N-1);   % change in t


% initial conditions for p(x), q(x), a, and c
p = zeros(N, n);
p(1, :) = 0.25*sin(3*X(1, :));
q = zeros(N, n);
q(1, :) = 0.2*cos(X(1, :));
a = 6;
c = 18.75;


testpq = p.^2 + q.^2;   % thm 1.1 condition
testac = abs(a)/(2*c);
tol = max(max(eps(testac), eps(testpq)), [], 'all') * 5;   % tolerance when comparing
thm = (testpq(1,:) - testac < tol);   % if eig(Q) <= sqrt(a/2c)
if(~all(thm, 'all'))
    error('The initial condition for theorem 1.1 is not satisfied.');
end


% boundary value (Dirichlet)
pi1 = 0; pi2 = 0;   % left and right bound of p
qi1 = 0; qi2 = 0;   % left and right bound of q
p(:, 1) = pi1;
p(:, end) = pi2;
q(:, 1) = qi1;
q(:, end) = qi2;


% initializing coefficient matrix for Crank Nicolson
r = dt / 2;
k = r / dx^2;
d1 = (1 + 2*k + a*r) + zeros(1, n);   % main diagonal of M
d2 = -k + zeros(1, n-1);   % off center diagonals of M
M = diag(d1) + diag(d2, 1) + diag(d2, -1);   % coefficient matrix
M(1, :) = 0; M(n, :) = 0; M(1,1) = 1; M(n, n) = 1;
[L, U] = lu(M);   % LU decomposition of M
bp = zeros(n, 1);   % solution vectors for p and q
bq = bp;

% time evolution of p and q
for time = 1:(N - 1)
    for xi = 2:(n - 1)
        % nonlinear terms of differential equation
        Vp = -2*c*((p(time, xi))^2 + (q(time, xi))^2) * p(time, xi);  
        Vq = -2*c*((p(time, xi))^2 + (q(time, xi))^2) * q(time, xi);

        % prediction of p(time + 1, xi) and q(time + 1, xi) using forward Euler method
        predp = p(time, xi) + dt*((p(time, xi + 1) - 2*p(time, xi) + p(time, xi - 1))/(dx^2) - a*p(time, xi) + Vp);
        predq = q(time, xi) + dt*((q(time, xi + 1) - 2*q(time, xi) + q(time, xi - 1))/(dx^2) - a*q(time, xi) + Vq);

        % prediction of nonlinear terms at next time step
        predVp = -2*c*(predp^2 + predq^2)*predp;
        predVq = -2*c*(predp^2 + predq^2)*predq;

        % linear terms of differential equation
        Up = k*p(time, xi + 1) + (1 - 2*k - a*r)*p(time, xi) + k*p(time, xi - 1);
        Uq = k*q(time, xi + 1) + (1 - 2*k - a*r)*q(time, xi) + k*q(time, xi - 1);

        % update solution vector for p and q
        bp(xi) = Up + r*(Vp + predVp);
        bq(xi) = Uq + r*(Vq + predVq);
    end
    bp(1) = pi1; bp(n) = pi2;
    bq(1) = qi1; bq(n) = qi2;

    p(time + 1, :) = U\(L\bp);
    q(time + 1, :) = U\(L\bq);
end

% check all eigenvalues with the theorem
eigs = sqrt(p.^2 + q.^2);    % positive eigenvalues of Q
tol = max(max(eps(sqrt(testac)), eps(eigs)), [], 'all') * 5;   % tolerance when comparing
thm = (eigs - sqrt(testac) < tol);   % if eig(Q) <= sqrt(a/2c)
if(all(thm,'all'))
    disp('Theorem 1.1 is satisfied for all timesteps')
else
    disp('Theorem 1.1 is not satisfied for some timesteps');
end