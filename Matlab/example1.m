% EXAMPLE1  Equilibrium and stability of the Level-2 attitude loop as rotor 2
%           approaches the boundary of Condition 1.
%
% PURPOSE
%   This script probes what happens to the Level-2 closed loop when the
%   rotor geometry is moved right up to the edge of Condition 1. Rotor 2
%   is placed at p2 = -[p; p], and p is swept towards the critical value
%
%       pcritic = (p3 + p4)/2 = [87.0; 87.0] mm,
%
%   at which Condition 1 stops holding.
%
%   The thrust command is held at the nominal hover thrust T = uav.Thover
%   (computed by the parameter file for the nominal geometry) for every p,
%   and the controller uses the original PX4 gains.
%
%   For each actuator location p the script
%     1. computes the zero-torque equilibrium rotor speeds wr* at thrust T,
%     2. computes the steady-state PWM commands
%            PWM* = (ar*wr* + dr*wr*²) / br,
%     3. linearizes the Level-2 closed loop and checks stability,
%   and prints the results as a table. Rows are marked "unstable" when the
%   closed loop has an eigenvalue with non-negative real part, and
%   "no equilibrium" when zero torque would need a negative squared rotor
%   speed.
%
% See also: SETEXPERIMENTALPARAMS, COMPUTEHOVERTHRUST, COMPUTELEVEL1EQPOINT,
%           LINEARIZEDMATRICESLEVEL2, CHECKGEOMETRY

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

clear;  clc;

%% --- Parameters and sweep ----------------------------------------------
uav = setExperimentalParams();

% Update back to original PX4 gains
uav.kp_wx = 0.15; uav.ki_wx = 0.20; uav.kd_wx = 0.003;
uav.kp_wy = 0.15; uav.ki_wy = 0.20; uav.kd_wy = 0.003;
uav.kp_wz = 0.20; uav.ki_wz = 0.10; uav.kd_wz = 0.00;
uav.Kpw = diag([uav.kp_wx, uav.kp_wy, uav.kp_wz]);
uav.Kiw = diag([uav.ki_wx, uav.ki_wy, uav.ki_wz]);
uav.Kdw = diag([uav.kd_wx, uav.kd_wy, uav.kd_wz]);

% Thrust command: nominal hover thrust, held fixed over the sweep
T = uav.Thover;

% Rotors 1, 3 and 4 stay fixed; only rotor 2 moves
uav.xl1 = 0.348;   uav.xl3 = 0.348;   uav.xl4 = 0.174;
uav.yl1 = 0.348;   uav.yl3 = 0.174;   uav.yl4 = 0.348;

uav.p1 = [ uav.xl1;  uav.yl1];
uav.p3 = [ uav.xl3; -uav.yl3];
uav.p4 = [-uav.xl4;  uav.yl4];

p_list = [87.3, 87.2, 87.1, 87.0, 86.9];   % actuator location p  (mm)

nP       = numel(p_list);
wr_star  = nan(nP, 4);      % equilibrium rotor speeds      (rad/s)
PWM_star = nan(nP, 4);      % steady-state PWM commands
status   = strings(nP, 1);  % "stable" / "unstable" / "no equilibrium"

for i = 1:nP
    p = p_list(i) / 1000;   % mm -> m

    %% --- Rotor 2 at -[p; p] ---------------------------------------------
    uav.xl2 = p;
    uav.yl2 = p;
    uav.p2  = [-uav.xl2; -uav.yl2];

    % Aerodynamic torque and thrust matrix  G (4×4)
    uav.G = [ -uav.ct*uav.yl1,  uav.ct*uav.yl2,  uav.ct*uav.yl3, -uav.ct*uav.yl4 ;
               uav.ct*uav.xl1, -uav.ct*uav.xl2,  uav.ct*uav.xl3, -uav.ct*uav.xl4 ;
               uav.cd,          uav.cd,         -uav.cd,         -uav.cd          ;
               uav.ct,          uav.ct,          uav.ct,          uav.ct          ];

    uav.Gtau = uav.G(1:3, :);   % torque allocation matrix  (3×4)
    uav.Gf   = uav.G(4,   :);   % thrust row                (1×4)

    %% --- Equilibrium at thrust T ----------------------------------------
    % Zero torque needs wr.^2 in the null space of Gtau. That direction has
    % a negative entry exactly when the hover speeds wrhover of this
    % geometry are complex; then no equilibrium exists at any thrust.
    [~, wrhover] = computeHoverThrust(uav);
    if ~isreal(wrhover)
        status(i) = "no equilibrium";
        continue
    end

    [~, ~, wr] = computeLevel1EqPoint(uav, zeros(3,1), T, false);
    wr(abs(wr) < 1e-6*max(abs(wr))) = 0;   % drop round-off at the Condition-1 boundary

    wr_star(i, :)  = wr';
    PWM_star(i, :) = (uav.ar/uav.br*wr + uav.dr/uav.br*wr.^2)';

    %% --- Linearization and stability ------------------------------------
    [~, ~, ~, ~, ~, ~, ~, ~, Ac1c2] = linearizedMatricesLevel2(uav, T);

    if max(real(eig(Ac1c2))) < 0
        status(i) = "stable";
    else
        status(i) = "unstable";
    end
end

%% --- Print table --------------------------------------------------------
fprintf('Equilibrium rotor speeds and PWM commands for different\n');
fprintf('actuator locations (p in mm).\n\n');

fprintf('%6s %7s %7s %7s %7s %7s %7s %7s %7s   %s\n', 'p', ...
    'wr1*', 'wr2*', 'wr3*', 'wr4*', 'PWM1*', 'PWM2*', 'PWM3*', 'PWM4*', 'status');
fprintf('%s\n', repmat('-', 1, 92));

for i = 1:nP
    if status(i) == "no equilibrium"
        dashes = repmat({'-'}, 1, 8);
        fprintf('%6.1f %7s %7s %7s %7s %7s %7s %7s %7s   %s\n', ...
            p_list(i), dashes{:}, status(i));
    else
        fprintf('%6.1f %7.1f %7.1f %7.1f %7.1f %7.3f %7.3f %7.3f %7.3f   %s\n', ...
            p_list(i), wr_star(i, :), PWM_star(i, :), status(i));
    end
end
fprintf('\n');
