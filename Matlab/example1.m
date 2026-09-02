% EXAMPLE1  Behaviour of the Level-2 attitude loop near the boundary of
%           Condition 1.
%
% PURPOSE
%   This script probes what happens to the Level-2 closed loop when the
%   rotor geometry is placed right at the edge of Condition 1, rather than
%   comfortably inside it.  The arm lengths below are chosen so that
%   rotor 2 sits almost exactly at the mirror image of the midpoint of
%   rotors 3 and 4,
%
%       pcritic = (p3 + p4)/2,        p2 ~= -pcritic,
%
%   which is the degenerate configuration at which Condition 1 stops
%   holding.  The offset between |p2| (0.0871 m) and |pcritic| (0.0870 m)
%   is what places the design marginally on one side of the boundary; the
%   script is meant to be re-run with that value nudged across pcritic to
%   compare the two cases.
%
%   The steps are:
%     1. Load default UAV parameters and set the near-critical geometry.
%     2. Validate the mixer and rotor geometry.
%     3. Linearise the Level-2 closed-loop dynamics and check stability.
%     4. Simulate the nonlinear system from a perturbed initial condition.
%     5. Plot the quaternion vector part response.
%
% See also: SETDEFAULTPARAMS, CHECKGEOMETRY, CHECKMIXER,
%           LINEARIZEDMATRICESLEVEL2, COMPUTELEVEL1EQPOINT, SIMULATELEVEL2
% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

clear;  clc;

%% --- Load default parameters and override attitude gain -----------------
uav        = setDefaultParams();

uav.xl1 = 0.348;   uav.xl2 = 0.0871;    uav.xl3 = 0.348;   uav.xl4 = 0.174;
uav.yl1 = 0.348;   uav.yl2 = 0.0871;    uav.yl3 = 0.174;   uav.yl4 = 0.348;

uav.p1 = [ uav.xl1;  uav.yl1];
uav.p2 = [-uav.xl2; -uav.yl2];
uav.p3 = [ uav.xl3; -uav.yl3];
uav.p4 = [-uav.xl4;  uav.yl4];

% Critical point for Condition 1, and the margin by which p2 misses it.
pcritic = (uav.p3 + uav.p4)/2;
margin  = norm(uav.p2 + pcritic);     % 0 -> exactly on the boundary
fprintf('  pcritic = [% .4f, % .4f] m\n', pcritic(1), pcritic(2));
fprintf('  ||p2 + pcritic|| = %.2e m  (0 = boundary of Condition 1)\n\n', margin);

% Aerodynamic torque and thrust matrix  G (4×4)
uav.G = [ -uav.ct*uav.yl1,  uav.ct*uav.yl2,  uav.ct*uav.yl3, -uav.ct*uav.yl4 ;
    uav.ct*uav.xl1, -uav.ct*uav.xl2,  uav.ct*uav.xl3, -uav.ct*uav.xl4 ;
    uav.cd,          uav.cd,         -uav.cd,         -uav.cd  ;
    uav.ct,          uav.ct,          uav.ct,          uav.ct  ];

uav.Gtau = uav.G(1:3, :);   % torque allocation matrix  (3×4)
uav.Gf   = uav.G(4,   :);   % thrust row                (1×4)

uav.wdmaxx = 10 * pi/180;   % (rad/s)
uav.wdmaxy = 10 * pi/180;
uav.wdmaxz = 10 * pi/180;
uav.wdmax  = [uav.wdmaxx; uav.wdmaxy; uav.wdmaxz];


%% --- Validate geometry and mixer ----------------------------------------
checkGeometry(uav);
checkMixer(uav);
computeMinThrust(uav, 20);
computeMaxThrust(uav, 20);

%% --- Operating point ----------------------------------------------------
T  = 0.5;             % collective thrust  (N)
qd = [1; 0; 0; 0];   % desired attitude quaternion  (identity → hover)

%% --- Linearisation and stability analysis -------------------------------
[~, ~, ~, ~, ~, ~, Ac1c2] = linearizedMatricesLevel2(uav, T);

eigvals     = eig(Ac1c2);
maxRealPart = max(real(eigvals));

fprintf('  Closed-loop eigenvalue analysis:\n');
fprintf('    max(Re(eig(Ac1c2))) = %.6f\n\n', maxRealPart);

if maxRealPart < 0
    fprintf('  [PASS] Equilibrium is exponentially stable.\n\n');
else
    fprintf('  [FAIL] Equilibrium is NOT exponentially stable.\n\n');
end

%% --- Compute equilibrium state for initialisation -----------------------
x1_star = computeLevel1EqPoint(uav, zeros(3,1), T);

%% --- Initial condition: small quaternion perturbation around hover ------
x2_init           = zeros(26, 1);
x2_init(7:10)     = qd + [0.01; 0.01; 0.01; 0.01];
x2_init(7:10)     = x2_init(7:10) / norm(x2_init(7:10));
x2_init(11:end)   = x1_star;

%% --- Simulate nonlinear dynamics ----------------------------------------
tspan = [0, 10];   % simulation horizon  (s)
[t, p, v, q, w, wr, z, wf, alpha] = simulateLevel2(uav, tspan, x2_init, qd, T);

%% --- Plot quaternion vector part response --------------------------------
plotLevel2Simulation(t, p, v, q, w, wr, z, wf, alpha, uav, qd, T);