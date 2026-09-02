function Tmax = computeMaxThrustGivenWd(uav, wd)
% COMPUTEMAXTHRUSTGIVENWD  Compute the maximum allowable collective thrust
%                          command for a given angular rate reference wd.
%
%   Tmax = computeMaxThrustGivenWd(uav, wd)
%
%   Computes the maximum collective thrust T such that the rotor speed
%   equilibrium point remains physically admissible (all rotor speeds
%   below their upper bound br/ar) for the specified angular rate
%   reference wd.
%
% INPUT
%   uav  - UAV parameter struct (see SETDEFAULTPARAMS) with fields:
%            .Gtau          (3x4) torque allocation matrix
%            .J             (3x3) inertia tensor
%            .p1, .p2, .p3, .p4  (2x1) rotor position vectors  (m)
%            .ar, .br       rotor first-order model coefficients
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
%   4. Find the maximum shift cmax such that vp + cmax*vn <= (br/ar)^2,
%      i.e. the shift at which the first rotor saturates at its upper bound.
%   5. Convert the shifted rotor speed vector to a maximum thrust value.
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
% See also: COMPUTEMINTHRUSTWORSTCASE, COMPUTELEVEL1EQPOINT, CHECKGEOMETRY,
%           ORIENTATION
% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------
    %% --- Right pseudoinverse of torque allocation matrix ----------------
    Ginv = uav.Gtau'*inv(uav.Gtau*uav.Gtau');
    %% --- Orientation coefficients from rotor geometry -------------------
    vn = [ orientation(-uav.p2,  uav.p4,  uav.p3) ;
           orientation(-uav.p1,  uav.p3,  uav.p4) ;
           orientation(-uav.p2,  uav.p4, -uav.p1) ;
           orientation(-uav.p1,  uav.p3, -uav.p2) ];
    %% --- Gyroscopic torque projected onto rotor speed space -------------
    vp = Ginv * cross(wd, uav.J * wd);
    cmax = (uav.br^2/uav.ar^2*ones(4,1) - vp)./vn;
    cmax = min(cmax);
    Tmax = sum((vp + cmax*vn).^(1/2))*uav.ar/(uav.br * (uav.m14 + uav.m24 + uav.m34 + uav.m44));
end