function [Ao1, B1, C1, K1, Ac1, B1w, B1T] = linearizedMatricesLevel1(uav, wd, T)
% LINEARIZEDMATRICESLEVEL1  Assemble the open- and closed-loop state-space
%                           matrices for the Level-1 angular-rate control loop.
%
%   [Ao1, B1, C1, K1, Ac1] = linearizedMatricesLevel1(uav, wd, T)
%   [Ao1, B1, C1, K1, Ac1, B1w, B1T] = linearizedMatricesLevel1(uav, wd, T)
%
%   Numeric counterpart of DERIVELEVEL1SYMBOLICS. Linearizes the Level-1
%   dynamics around the equilibrium point computed by COMPUTELEVEL1EQPOINT
%   and returns the compact state-space matrices used for controller design.
%
% STATE VECTOR  x1 (16×1)
%   x1 = [ w        (3×1)  body angular rate           (rad/s)  ]
%        [ wr       (4×1)  rotor speeds                (rad/s)  ]
%        [ z        (3×1)  angular-rate integrator     (rad)    ]
%        [ wf       (3×1)  filtered angular rate       (rad/s)  ]
%        [ alpha    (3×1)  angular acceleration        (rad/s²) ]
%
% ROTOR MODEL
%   dwr = -ar*wr + br*PWM - dr*wr²     (dr: aerodynamic load coefficient)
%   so the wr-block of Ao1 is  -ar*I - 2*dr*diag(wr*)
%
% INPUT
%   uav  - UAV parameter struct (see SETDEFAULTPARAMS) with fields:
%            .J              (3×3) inertia matrix
%            .Gtau           (3×4) torque-allocation matrix
%            .M_w            (4×3) torque columns of the mixer M
%            .M_T            (4×1) thrust column of the mixer M
%            .ar, .br, .dr   rotor model coefficients (scalars)
%            .kp_wx/wy/wz    proportional PID gains (scalars)
%            .ki_wx/wy/wz    integral     PID gains (scalars)
%            .kd_wx/wy/wz    derivative   PID gains (scalars)
%            .wc             Butterworth filter cut-off frequency (rad/s)
%            (plus the fields required by COMPUTELEVEL1EQPOINT)
%   wd   - (3×1) desired angular velocity at equilibrium (rad/s)
%   T    - collective thrust command at equilibrium
%
% OUTPUT
%   Ao1  - (16×16) open-loop Jacobian  d(fo1)/dx1 at x1*
%   B1   - (16×3)  input matrix for the feedback torque demand  -K1*C1*x1
%   C1   - (9×16)  output matrix  y = [w; z; alpha]
%   K1   - (3×9)   PID gain matrix  [Kpw, Kiw, Kdw]
%   Ac1  - (16×16) closed-loop Jacobian  Ao1 - B1*K1*C1
%   B1w  - (16×3)  input matrix for the angular-rate reference wd
%   B1T  - (16×1)  input matrix for the thrust command T
%
% EQUATIONS
%   Compact form (see DERIVELEVEL1SYMBOLICS):
%       fc1 = fo1(x1) - B1*K1*C1*x1 + B1T*T + B1w*wd
%   Linearization about x1*, with deviations dx1, dwd, dT:
%       d(dx1)/dt = Ac1*dx1 + B1w*dwd + B1T*dT,    Ac1 = Ao1 - B1*K1*C1
%
% EXAMPLE
%   uav = setDefaultParams();
%   T   = computeHoverThrust(uav);
%   [Ao1, B1, C1, K1, Ac1] = linearizedMatricesLevel1(uav, zeros(3,1), T);
%   eig(Ac1)   % check closed-loop eigenvalues
%
% See also: DERIVELEVEL1SYMBOLICS, COMPUTELEVEL1EQPOINT, LINEARIZEDMATRICESLEVEL2,
%           TOOLS.SKEW

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

    %% --- PID gain matrix  K1 (3×9) ---------------------------------------
    Kpw = diag([uav.kp_wx, uav.kp_wy, uav.kp_wz]);
    Kiw = diag([uav.ki_wx, uav.ki_wy, uav.ki_wz]);
    Kdw = diag([uav.kd_wx, uav.kd_wy, uav.kd_wz]);
    K1  = [Kpw, Kiw, Kdw];

    %% --- Input matrices  B1, B1w, B1T ------------------------------------
    %
    %   fc1 = fo1 - B1*K1*C1*x1 + B1T*T + B1w*wd
    %
    %   B1   : input matrix for the feedback torque demand  -K1*C1*x1
    %   B1w  : feedforward matrix for reference angular rate
    %   B1T  : feedforward vector for thrust T
    B1  = [ zeros(3,3) ; uav.br*uav.M_w     ; zeros(3,3) ; zeros(3,3) ; zeros(3,3) ];
    B1w = [ zeros(3,3) ; uav.br*uav.M_w*Kpw ;    -eye(3) ; zeros(3,3) ; zeros(3,3) ];
    B1T = [ zeros(3,1) ; uav.br*uav.M_T     ; zeros(3,1) ; zeros(3,1) ; zeros(3,1) ];

    %% --- Output matrix  C1 (9×16):  y = [w; z; alpha] --------------------
    C1 = [ eye(3),    zeros(3,4), zeros(3,3), zeros(3,3), zeros(3,3) ;   % w
           zeros(3),  zeros(3,4),    eye(3),  zeros(3,3), zeros(3,3) ;   % z
           zeros(3),  zeros(3,4), zeros(3,3), zeros(3,3),    eye(3)  ];  % alpha

    %% --- Equilibrium point  x1* ------------------------------------------
    [~, ~, wr_star] = computeLevel1EqPoint(uav, wd, T);

    %% --- Open-loop Jacobian  Ao1 = d(fo1)/dx1 |_{x1*}  (16×16) -----------
    Ao1 = zeros(16, 16);

    % w-dot  (rows 1:3)
    Ao1(1:3,  1:3)  = uav.J \ (Tools.skew(uav.J*wd) - Tools.skew(wd)*uav.J);
    Ao1(1:3,  4:7)  = 2 * (uav.J \ uav.Gtau) * diag(wr_star);

    % wr-dot  (rows 4:7)
    Ao1(4:7,  4:7)  = -uav.ar * eye(4) - 2 * uav.dr * diag(wr_star);

    % z-dot  (rows 8:10)
    Ao1(8:10, 1:3)  = eye(3);

    % wf-dot → alpha coupling  (rows 11:13)
    Ao1(11:13, 14:16) = eye(3);

    % alpha-dot  (rows 14:16)  — 2nd-order Butterworth
    Ao1(14:16,  1:3)  =  uav.wc^2 * eye(3);
    Ao1(14:16, 11:13) = -uav.wc^2 * eye(3);
    Ao1(14:16, 14:16) = -sqrt(2) * uav.wc * eye(3);

    %% --- Closed-loop Jacobian  Ac1 = Ao1 - B1*K1*C1 ----------------------
    Ac1 = Ao1 - B1*K1*C1;

end
