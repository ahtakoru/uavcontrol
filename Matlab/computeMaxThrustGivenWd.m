function Tmax = computeMaxThrustGivenWd(uav, wd)
% COMPUTEMAXTHRUSTGIVENWD  Compute the maximum allowable collective thrust
%                          command for a given angular rate reference wd.
%
%   Tmax = computeMaxThrustGivenWd(uav, wd)
%
%   Computes the maximum collective thrust T such that the rotor speed
%   equilibrium point remains physically admissible (all rotor speeds
%   at or below their upper bound wrmax) for the specified angular rate
%   reference wd.
%
% INPUT
%   uav  - UAV parameter struct (see SETDEFAULTPARAMS) with fields:
%            .Gtau          (3x4) torque allocation matrix
%            .J             (3x3) inertia tensor
%            .p1, .p2, .p3, .p4  (2x1) rotor position vectors  (m)
%            .ar, .br, .dr  rotor model coefficients:
%                           dwr = -ar*wr + br*PWM - dr*wr²
%            .wrmax         maximum rotor speed (PWM = 1)  (rad/s)
%            .m14, .m24, .m34, .m44  thrust mixer coefficients
%   wd   - (3x1) desired angular rate reference  (rad/s)
%
% OUTPUT
%   Tmax - scalar maximum allowable collective thrust command  (N)
%
% ALGORITHM
%   1. Compute the minimum-norm torque allocation:
%        Ginv = Gtau' * (Gtau * Gtau')^{-1}   (right pseudoinverse)
%   2. Project the gyroscopic torque cross(wd, J*wd) onto rotor space:
%        vp = Ginv * cross(wd, J*wd)
%   3. Compute the orientation coefficients vn from rotor geometry.
%   4. Find the maximum shift cmax such that vp + cmax*vn <= wrmax^2,
%      i.e. the shift at which the first rotor saturates at its upper bound,
%      where wrmax = uav.wrmax is the positive root of  dr*wr² + ar*wr = br
%      (rotor steady state at PWM = 1).
%   5. Convert the shifted rotor speeds wr = sqrt(vp + cmax*vn) to thrust
%      by summing the rotor steady states (torque columns of M sum to zero):
%        Tmax = sum(ar*wr + dr*wr²) / (br * (m14 + m24 + m34 + m44))
%
%   Condition 1 guarantees vn > 0 componentwise, so every rotor imposes an
%   upper bound on the shift and cmax is finite.
%
% EXAMPLE
%   uav  = setDefaultParams();
%   wd   = [0.5; 0.3; 0.1];
%   Tmax = computeMaxThrustGivenWd(uav, wd);
%   fprintf('Maximum thrust: %.4f\n', Tmax);
%
% See also: COMPUTEMAXTHRUST, COMPUTEMINTHRUSTGIVENWD, COMPUTELEVEL1EQPOINT, CHECKGEOMETRY,
%           TOOLS.ORIENTATION
% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------
    %% --- Right pseudoinverse of torque allocation matrix ----------------
    Ginv = uav.Gtau'*inv(uav.Gtau*uav.Gtau');
    %% --- Orientation coefficients from rotor geometry -------------------
    vn = [ Tools.orientation(-uav.p2,  uav.p4,  uav.p3) ;
           Tools.orientation(-uav.p1,  uav.p3,  uav.p4) ;
           Tools.orientation(-uav.p2,  uav.p4, -uav.p1) ;
           Tools.orientation(-uav.p1,  uav.p3, -uav.p2) ];
    %% --- Gyroscopic torque projected onto rotor speed space -------------
    vp = Ginv * cross(wd, uav.J * wd);

    cmax = (uav.wrmax^2*ones(4,1) - vp)./vn;
    cmax = min(cmax);
    s = vp + cmax*vn;
    Tmax = sum(s.^(1/2))*uav.ar + sum(s)*uav.dr;
    Tmax = Tmax / (uav.br * (uav.m14 + uav.m24 + uav.m34 + uav.m44));
end