function [Thover, wrhover] = computeHoverThrust(uav)
% COMPUTEHOVERTHRUST  Compute the collective thrust command required to hover.
%
%   Thover = computeHoverThrust(uav)
%   [Thover, wrhover] = computeHoverThrust(uav)
%
%   Finds the rotor speeds that produce zero body torque and a total thrust
%   equal to the vehicle weight, then maps them back through the rotor
%   steady state and the mixer to the thrust command T.
%
% INPUT
%   uav  - UAV parameter struct (see SETDEFAULTPARAMS) with fields:
%            .G              (4×4) aerodynamic torque/thrust matrix
%            .M              (4×4) mixer matrix
%            .m              total mass                    (kg)
%            .ar, .br, .dr   rotor model coefficients
%                            (dwr = -ar*wr + br*PWM - dr*wr^2)
%
% OUTPUT
%   Thover  - scalar thrust command at hover (same units as T)
%   wrhover - (4×1) rotor speeds at hover    (rad/s)
%
% ALGORITHM
%   1. Hover rotor speeds:   G * wrhover.^2 = [0; 0; 0; m*g]
%   2. Rotor steady state:   PWM = (ar*wrhover + dr*wrhover.^2) / br
%   3. Mixer inversion:      [tau; Thover] = M^{-1} * PWM
%
% EXAMPLE
%   uav    = setExperimentalParams();
%   Thover = computeHoverThrust(uav);
%
% See also: SETEXPERIMENTALPARAMS, COMPUTEMAXTHRUST, COMPUTEMINTHRUST

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

    wrhover = (inv(uav.G)*[0; 0; 0; uav.m*9.81]).^(1/2);
    Thover  = [0,0,0,1]*inv(uav.M)*(uav.ar/uav.br*wrhover + uav.dr/uav.br*wrhover.^2);

end
