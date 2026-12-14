function [Tmax, wd_worst] = computeMaxThrust(uav, N, verbose)
% COMPUTEMAXTHRUST  Compute the worst-case maximum allowable thrust
%                   command over all angular rate references in
%                   [-wdmax, wdmax].
%
%   Tmax = computeMaxThrust(uav, N)
%   [Tmax, wd_worst] = computeMaxThrust(uav, N, verbose)
%
%   Evaluates computeMaxThrustGivenWd over an N×N×N grid spanning the full
%   angular rate reference space and returns the minimum (worst-case) value.
%   This determines the maximum collective thrust T that keeps every rotor
%   speed of the equilibrium at or below wrmax for any wd in the rate limit
%   box.
%
% INPUT
%   uav     - UAV parameter struct (see SETDEFAULTPARAMS) with fields:
%               .wdmaxx, .wdmaxy, .wdmaxz  angular rate limits  (rad/s)
%               (all fields required by COMPUTEMAXTHRUSTGIVENWD)
%   N       - scalar grid resolution per axis (total evaluations: N^3)
%               recommended: N = 10 for a quick check, N = 30 for accuracy
%   verbose - (optional) logical; true prints the search bounds and the
%             worst-case result, false runs silently. Default: true.
%
% OUTPUT
%   Tmax     - scalar worst-case maximum allowable collective thrust  (N)
%              Tmax = min_{wd in [-wdmax, wdmax]} computeMaxThrustGivenWd(uav, wd)
%   wd_worst - (3×1) angular rate reference at which Tmax is attained  (rad/s)
%
% EXAMPLE
%   uav  = setDefaultParams();
%   Tmax = computeMaxThrust(uav, 20);          % prints results
%   Tmax = computeMaxThrust(uav, 20, false);   % silent
%   fprintf('Set T < %.4f to guarantee admissibility.\n', Tmax);
%
% See also: COMPUTEMAXTHRUSTGIVENWD, COMPUTEMINTHRUST, SETDEFAULTPARAMS

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

    if nargin < 3 || isempty(verbose)
        verbose = true;
    end

    %% --- Print search bounds --------------------------------------------
    if verbose
        fprintf('\n');
        fprintf('Maximum allowable thrust command computation. \n');
        fprintf('  Angular rate limits:\n');
        fprintf('    wdmaxx = %.4f rad/s  (%.2f deg/s)\n', uav.wdmaxx, rad2deg(uav.wdmaxx));
        fprintf('    wdmaxy = %.4f rad/s  (%.2f deg/s)\n', uav.wdmaxy, rad2deg(uav.wdmaxy));
        fprintf('    wdmaxz = %.4f rad/s  (%.2f deg/s)\n', uav.wdmaxz, rad2deg(uav.wdmaxz));
        fprintf('  Grid resolution: N = %d  (%d total evaluations)\n\n', N, N^3);
    end

    %% --- Build 3D meshgrid ----------------------------------------------
    wx = linspace(-uav.wdmaxx, uav.wdmaxx, N);
    wy = linspace(-uav.wdmaxy, uav.wdmaxy, N);
    wz = linspace(-uav.wdmaxz, uav.wdmaxz, N);

    [WX, WY, WZ] = meshgrid(wx, wy, wz);

    %% --- Evaluate Tmax at every grid point ------------------------------
    Tmax_grid = zeros(size(WX));

    for i = 1:numel(WX)
        wd           = [WX(i); WY(i); WZ(i)];
        Tmax = computeMaxThrustGivenWd(uav, wd);
        Tmax_grid(i) = Tmax;
    end

    %% --- Extract worst-case result --------------------------------------
    [Tmax, idx_max] = min(Tmax_grid(:));
    wd_worst        = [WX(idx_max); WY(idx_max); WZ(idx_max)];

    if verbose
        fprintf('  Worst-case result:\n');
        fprintf('    wd_worst = [% .4f, % .4f, % .4f] rad/s\n', ...
            wd_worst(1), wd_worst(2), wd_worst(3));
        fprintf('    Tmax     < %.6f\n\n', Tmax);
    end

end