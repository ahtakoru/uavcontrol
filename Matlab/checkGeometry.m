function prob = checkGeometry(uav, verbose)
% CheckGeometry  Verify UAV rotor-placement geometric conditions.
%
%   prob = checkGeometry(uav)
%   prob = checkGeometry(uav, verbose)
%
%   Checks whether the rotor positions satisfy the convexity/orientation
%   conditions required for controllability of the torque-allocation matrix.
%   Condition 1 is mandatory; the Reference Condition is informational only.
%
% INPUT
%   uav  - UAV parameter struct with fields:
%            .p1, .p2, .p3, .p4  (3×1) rotor position vectors in body frame (m)
%   verbose - (optional) logical; true prints the check results to the
%             command window, false runs silently. Default: true.
%
% OUTPUT
%   prob - Scalar flag:  0 = all mandatory conditions satisfied
%                        1 = Condition 1 violated (configuration invalid)
%
% ALGORITHM
%   Each sub-check calls Tools.orientation(A, B, C), which returns the sign of the
%   scalar triple product (or 2-D cross product) of the three position vectors.
%   A strictly positive result indicates correct half-plane placement.
%
% EXAMPLE
%   prob = checkGeometry(uav);          % prints results
%   prob = checkGeometry(uav, false);   % silent
%   if prob, error('Invalid rotor geometry — check p1..p4.'); end
%
% See also: TOOLS.ORIENTATION, COMPUTELEVEL1EQPOINT

% --------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% --------------------------------------------------------------------------
    if nargin < 2 || isempty(verbose)
        verbose = true;
    end

    if verbose
        fprintf('Actuator Placement Geometry Requirements Validation.\n');
    end
    prob = 0;

    %% --- Condition 1: mandatory geometry check ----------------------------
    cond1 = Tools.orientation(-uav.p2,  uav.p4, -uav.p1) > 0 && ...
            Tools.orientation(-uav.p1,  uav.p3, -uav.p2) > 0 && ...
            Tools.orientation(-uav.p2,  uav.p4,  uav.p3) > 0 && ...
            Tools.orientation(-uav.p1,  uav.p3,  uav.p4) > 0;

    if ~cond1
        prob = 1;
    end

    if verbose
        if cond1
            fprintf('  [PASS] Condition 1 satisfied.\n');
        else
            fprintf('  [FAIL] Condition 1 NOT satisfied — actuator placement geometry is invalid.\n');
        end
    end

    %% --- Reference Condition: informational only --------------------------
    cond_ref = Tools.orientation( uav.p1,  uav.p4,  uav.p2) > 0 && ...
               Tools.orientation( uav.p2,  uav.p3,  uav.p1) > 0 && ...
               Tools.orientation( uav.p1,  uav.p4,  uav.p3) > 0 && ...
               Tools.orientation( uav.p2,  uav.p3,  uav.p4) > 0;

    if verbose
        if cond_ref
            fprintf('  [INFO] Reference condition satisfied.\n\n');
        else
            fprintf('  [INFO] Reference condition NOT satisfied (non-critical).\n\n');
        end
    end

end