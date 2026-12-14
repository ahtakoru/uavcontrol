function [Ao1o2, Bo1o2, Co1o2, Ko1o2, Ac1o2, Bc1o2, Cc1o2, Kc1o2, Ac1c2] = linearizedMatricesLevel2(uav, T)
% LINEARIZEDMATRICESLEVEL2  Assemble the open- and closed-loop state-space
%                           matrices for the Level-2 attitude control loop.
%
%   [Ao1o2, Bo1o2, Co1o2, Ko1o2, Ac1o2, Bc1o2, Cc1o2, Kc1o2, Ac1c2] = ...
%       linearizedMatricesLevel2(uav, T)
%
%   Numeric counterpart of DERIVELEVEL2SYMBOLICS. Linearizes the coupled
%   Level-1 / Level-2 dynamics around the hover equilibrium point
%   (qe_vec = 0, w = 0, i.e. wd = 0) and returns the state-space matrices
%   and gains for two configurations:
%     - Open Level-1,   Open Level-2   → Ao1o2, Bo1o2, Co1o2, Ko1o2
%     - Closed Level-1, Open Level-2   → Ac1o2, Bc1o2, Cc1o2, Kc1o2
%   Closing the loop in either form, A - B*K*C, gives the same fully
%   closed-loop matrix Ac1c2, which is also returned.
%
%   The Level-1 blocks (Ao1, B1, C1, K1, Ac1, B1w) are taken from
%   LINEARIZEDMATRICESLEVEL1 evaluated at hover (wd = 0).
%
% STATE VECTOR  x2_red (19×1) — reduced order (qe0 eliminated via unit norm)
%   x2_red = [ qe_vec  (3×1)  quaternion imaginary part         (—)     ]
%            [ w       (3×1)  body angular rate                 (rad/s) ]
%            [ wr      (4×1)  rotor speeds                      (rad/s) ]
%            [ z       (3×1)  angular-rate integrator           (rad)   ]
%            [ wf      (3×1)  filtered angular rate             (rad/s) ]
%            [ alpha   (3×1)  angular acceleration              (rad/s²)]
%   (qe0 eliminated via unit-norm constraint: qe0 = sqrt(1-qe1²-qe2²-qe3²))
%
% CONTROL ARCHITECTURE
%   Level 2:  wd   = -Kpq * qe_vec          (attitude → rate reference)
%   Level 1:  tau  = -K1  * C1 * x1 + ...  (rate PID with Butterworth)
%   Open/open gain:     Ko1o2 = [ Kpq,        0,   0,   0  ]
%                               [ Kpw*Kpq,  Kpw, Kiw, Kdw  ]
%   Closed/open gain:   Kc1o2 = Kpq
%
% BLOCK STRUCTURE  (x2_red = [qe_vec; x1])
%   Ao1o2 = [ 0  a212 ]    Ac1o2 = [ 0  a212 ]    a212 = [ I/2  0 ... 0 ]
%           [ 0  Ao1  ]            [ 0  Ac1  ]    (dqe_vec ≈ w/2 at hover)
%   Bo1o2 = [ 0    0  ]    Bc1o2 = [ 0   ]
%           [ Bwd  B1 ]            [ B1w ]        Bwd: wd enters dz = w - wd
%   Co1o2 = blkdiag(I, C1)  Cc1o2 = [ I  0 ]
%
% INPUT
%   uav  - UAV parameter struct (see SETDEFAULTPARAMS) with fields:
%            .Kpq            (3×3) Level-2 attitude gain matrix
%            (plus the fields required by LINEARIZEDMATRICESLEVEL1)
%   T    - collective thrust command at equilibrium
%
% OUTPUT
%   Ao1o2  - (19×19) open-loop system matrix   (open L1, open L2)
%   Bo1o2  - (19×6)  input matrix for [wd; tau] (open L1, open L2)
%   Co1o2  - (12×19) output matrix  [qe_vec; w; z; alpha]
%   Ko1o2  - (6×12)  combined gain matrix      (open L1, open L2)
%   Ac1o2  - (19×19) system matrix             (closed L1, open L2)
%   Bc1o2  - (19×3)  input matrix for wd       (closed L1, open L2)
%   Cc1o2  - (3×19)  output matrix  qe_vec     (closed L1, open L2)
%   Kc1o2  - (3×3)   attitude gain matrix Kpq  (closed L1, open L2)
%   Ac1c2  - (19×19) closed-loop system matrix (closed L1, closed L2)
%                      Ac1c2 = Ao1o2 - Bo1o2*Ko1o2*Co1o2
%                            = Ac1o2 - Bc1o2*Kc1o2*Cc1o2
%
% EXAMPLE
%   uav = setDefaultParams();
%   T   = computeHoverThrust(uav);
%   [~,~,~,~,~,~,~,~, Ac1c2] = linearizedMatricesLevel2(uav, T);
%   eig(Ac1c2)
%
% See also: DERIVELEVEL2SYMBOLICS, LINEARIZEDMATRICESLEVEL1, COMPUTELEVEL1EQPOINT,
%           SETDEFAULTPARAMS

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

    %% --- Level-1 blocks at hover  (wd = 0) ------------------------------
    [Ao1, B1, C1, K1, Ac1, B1w] = linearizedMatricesLevel1(uav, zeros(3,1), T);

    %% --- Gain matrices ---------------------------------------------------
    Kpw   = K1(:, 1:3);    % Level-1 proportional gain  (K1 = [Kpw, Kiw, Kdw])

    % Closed/open form: Level-2 attitude gain  Kpq (3×3)
    Kc1o2 = uav.Kpq;

    % Open/open form: combined gain  (6×12)
    Ko1o2 = [ Kc1o2,     zeros(3,9) ;
              Kpw*Kc1o2, K1         ];

    % Quaternion kinematics row (linearized):  dqe_vec ≈ (1/2)*w  at hover
    a212 = [0.5*eye(3), zeros(3,13)];

    %% --- Case A: Open Level-1, Open Level-2 ------------------------------
    Ao1o2 = [ zeros(3,3),  a212 ;
              zeros(16,3), Ao1  ];

    % Input matrix for [wd; tau]; in the open/open form wd only enters dz = w - wd
    Bwd   = [ zeros(7,3); -eye(3); zeros(6,3) ];
    Bo1o2 = [ zeros(3,6) ;
              Bwd,  B1   ];

    % Output matrix: selects [qe_vec; w; z; alpha] from [qe_vec; x1]
    Co1o2 = blkdiag(eye(3), C1);

    Ac1c2 = Ao1o2 - Bo1o2*Ko1o2*Co1o2;

    %% --- Case B: Closed Level-1, Open Level-2 ----------------------------
    Ac1o2 = [ zeros(3,3),  a212 ;
              zeros(16,3), Ac1  ];

    % Input matrix: wd enters via the rate-error and Kpw feedforward (= B1w)
    Bc1o2 = [ zeros(3,3) ;
              B1w        ];

    % Output matrix: selects qe_vec from [qe_vec; x1]
    Cc1o2 = [ eye(3), zeros(3,16) ];

end
