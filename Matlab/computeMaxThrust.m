function [Tmax, wd_worst] = computeMaxThrust(uav, N)
% COMPUTEMAXTHRUSTWORSTCASE  Compute the worst-case maximum allowable thrust
%                            command over all angular rate references in
%                            [-wdmax, wdmax].
%
%   Tmax = computeMaxThrust(uav, N)
%
%   Evaluates computeMaxThrustGivenWd over an N×N×N grid spanning the full
%   angular rate reference space and returns the maximum (worst-case) value.
%   This determines the minimum collective thrust T that guarantees physical
%   admissibility of the rotor speed equilibrium for any wd in the rate limit
%   box.
%
% INPUT
%   uav  - UAV parameter struct (see SETDEFAULTPARAMS) with fields:
%            .wdmaxx, .wdmaxy, .wdmaxz  angular rate limits  (rad/s)
%            (all fields required by COMPUTEMINTHRUSTGIVENWD)
%   N    - scalar grid resolution per axis (total evaluations: N^3)
%            recommended: N = 10 for a quick check, N = 30 for accuracy
%
% OUTPUT
%   Tmax - scalar worst-case maximum allowable collective thrust  (N)
%          Tmax = max_{wd in [-wdmax, wdmax]} computeMaxThrustGivenWd(uav, wd)
%
% EXAMPLE
%   uav  = setDefaultParams();
%   Tmin = computeMinThrustWorstCase(uav, 20);
%   fprintf('Set T > %.4f to guarantee admissibility.\n', Tmin);
%
% See also: COMPUTEMINTHRUSTGIVENWD, SETDEFAULTPARAMS, CHECKGEOMETRY

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

    %% --- Print search bounds --------------------------------------------
    fprintf('\n');
    fprintf('Maximum allowable thrust command computation. \n');
    fprintf('  Angular rate limits:\n');
    fprintf('    wdmaxx = %.4f rad/s  (%.2f deg/s)\n', uav.wdmaxx, rad2deg(uav.wdmaxx));
    fprintf('    wdmaxy = %.4f rad/s  (%.2f deg/s)\n', uav.wdmaxy, rad2deg(uav.wdmaxy));
    fprintf('    wdmaxz = %.4f rad/s  (%.2f deg/s)\n', uav.wdmaxz, rad2deg(uav.wdmaxz));
    fprintf('  Grid resolution: N = %d  (%d total evaluations)\n\n', N, N^3);

    %% --- Build 3D meshgrid ----------------------------------------------
    wx = linspace(-uav.wdmaxx, uav.wdmaxx, N);
    wy = linspace(-uav.wdmaxy, uav.wdmaxy, N);
    wz = linspace(-uav.wdmaxz, uav.wdmaxz, N);

    [WX, WY, WZ] = meshgrid(wx, wy, wz);

    %% --- Evaluate Tmin at every grid point ------------------------------
    Tmax_grid = zeros(size(WX));

    for i = 1:numel(WX)
        wd           = [WX(i); WY(i); WZ(i)];
        Tmax = computeMaxThrustGivenWd(uav, wd);
        Tmax_grid(i) = Tmax;
    end

    %% --- Extract worst-case result --------------------------------------
    [Tmax, idx_max] = min(Tmax_grid(:));
    wd_worst        = [WX(idx_max); WY(idx_max); WZ(idx_max)];

    fprintf('  Worst-case result:\n');
    fprintf('    wd_worst = [% .4f, % .4f, % .4f] rad/s\n', ...
        wd_worst(1), wd_worst(2), wd_worst(3));
    fprintf('    Tmax     < %.6f\n\n', Tmax);

end