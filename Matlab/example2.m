% EXAMPLE2  Stability map of the Level-2 attitude gains with adaptive zoom.
%
% PURPOSE
%   This script demonstrates how to:
%     1. Load experimental UAV parameters and validate geometry and mixer.
%     2. Linearize the Level-1 closed / Level-2 open loop once, giving
%            Ac1c2(K) = Ac1o2 - Bc1o2*K*Cc1o2,   K = diag(kp_q1, kp_q2, kp_q3).
%     3. Sweep the attitude gains over a 3-D grid and mark each combination
%        stable (spectral abscissa < 0) or unstable.
%     4. Zoom in on the stability boundary automatically, one figure per
%        grid spacing dK = 5, 1, 0.1, 0.01.
%
% ADAPTIVE ZOOM
%   Only the first grid is set by hand: kp_q1, kp_q2, kp_q3 in 5:5:60.
%   On every grid, k* is the stable gain triple with the largest gain sum
%   kp_q1 + kp_q2 + kp_q3, i.e. the most aggressive stable gains. One step
%   further, k* + dK, the loop is unstable, so the boundary is crossed
%   inside the cell [k*, k* + dK]. That cell, sampled with the next dK,
%   is the next grid.
%
%   Each gain combination is drawn as a cube of edge dK/2 centered at the
%   gain triple: red = stable, black = unstable. The cell chosen for the
%   next zoom is outlined in blue.
%
% See also: SETEXPERIMENTALPARAMS, CHECKGEOMETRY, CHECKMIXER,
%           LINEARIZEDMATRICESLEVEL2

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

clear; clc; close all;

%% --- Load parameters and validate ---------------------------------------
uav = setExperimentalParams();

assert(~checkGeometry(uav, false), 'example2:geometry', ...
       'Rotor geometry violates Condition 1.');
assert(~checkMixer(uav, false), 'example2:mixer', ...
       'Mixer matrix violates a mandatory property.');

%% --- Linearization at the hover operating point --------------------------
T = uav.Thover;
[~, ~, ~, ~, Ac1o2, Bc1o2, Cc1o2] = linearizedMatricesLevel2(uav, T);

%% --- Zoom settings ------------------------------------------------------
dK_list = [5, 1, 0.1, 0.01];          % grid spacing at each zoom level
kq      = repmat({5:5:60}, 1, 3);     % first grid for kp_q1, kp_q2, kp_q3

%% --- Stability analysis, adaptive zoom and plots ------------------------
for level = 1:numel(dK_list)
    dK = dK_list(level);

    [K1, K2, K3] = ndgrid(kq{:});
    gains  = [K1(:), K2(:), K3(:)];
    alpha  = spectralAbscissa(Ac1o2, Bc1o2, Cc1o2, gains);
    stable = alpha < 0;

    % Cell for the next zoom level: [k*, k* + dK]
    if level < numel(dK_list)
        kStar = lastStableGain(gains, stable);
        if spectralAbscissa(Ac1o2, Bc1o2, Cc1o2, kStar + dK) < 0
            warning('example2:boundaryOutsideCell', ...
                    'k* + dK is still stable at dK = %g; the boundary lies beyond the grid.', dK);
        end
        zoomCell = [kStar; kStar + dK];
    else
        zoomCell = [];
    end

    plotStabilityMap(gains, stable, dK, zoomCell);
    printSummary(stable, dK, zoomCell);

    % Next grid: the zoom cell sampled with the next, finer dK
    if ~isempty(zoomCell)
        steps = dK_list(level+1) * (0:round(dK/dK_list(level+1)));
        kq    = arrayfun(@(k) k + steps, kStar, 'UniformOutput', false);
    end
end

%% ========================================================================
%  Local functions
%  ========================================================================

function alpha = spectralAbscissa(Ac1o2, Bc1o2, Cc1o2, gains)
% Spectral abscissa of Ac1o2 - Bc1o2*diag(k)*Cc1o2 for each row k of gains.
    alpha = zeros(size(gains, 1), 1);
    for n = 1:size(gains, 1)
        A        = Ac1o2 - Bc1o2*diag(gains(n, :))*Cc1o2;
        alpha(n) = max(real(eig(A)));
    end
end

function kStar = lastStableGain(gains, stable)
% Stable gain triple with the largest gain sum (most aggressive stable gains).
    S = gains(stable, :);
    if isempty(S)
        error('example2:noStableGain', 'No stable gain combination on this grid.');
    end
    [~, i] = max(sum(S, 2));
    kStar  = S(i, :);
end

function plotStabilityMap(gains, stable, dK, zoomCell)
% Draw every gain combination as a cube (edge dK/2): red = stable,
% black = unstable. Outline the next zoom cell, if any, in blue.
    figure('Color', 'w', 'Name', sprintf('Stability map, dK = %g', dK));
    hold on;  grid on;  box on;

    style = {'FaceAlpha', 0.35, 'EdgeAlpha', 0.25};
    h     = [cubePatch(gains( stable, :), dK/2, 'FaceColor', 'r', 'EdgeColor', 'r', style{:}), ...
             cubePatch(gains(~stable, :), dK/2, 'FaceColor', 'k', 'EdgeColor', 'k', style{:})];
    names = {'Stable', 'Unstable'};

    if ~isempty(zoomCell)
        h(end+1)     = cubePatch(mean(zoomCell, 1), dK, ...
                                 'FaceColor', 'none', 'EdgeColor', 'b', 'LineWidth', 2);
        names{end+1} = 'Next zoom cell';
    end

    xlabel('$k_{\mathrm{p}}^{q_1}$', 'Interpreter', 'latex', 'FontSize', 16);
    ylabel('$k_{\mathrm{p}}^{q_2}$', 'Interpreter', 'latex', 'FontSize', 16);
    zlabel('$k_{\mathrm{p}}^{q_3}$', 'Interpreter', 'latex', 'FontSize', 16);
    title(sprintf('$\\Delta K = %g$', dK), 'Interpreter', 'latex', 'FontSize', 14);
    set(gca, 'FontSize', 12, 'TickLabelInterpreter', 'latex');

    axis equal tight;
    view(45, 30);
    rotate3d on;

    legend(h, names, 'Interpreter', 'latex', 'Location', 'best');
end

function h = cubePatch(centers, edge, varargin)
% One patch object holding a cube of the given edge length at each center.
% Extra name-value pairs are passed on to patch.
    V0 = 0.5*edge * [-1 -1 -1;  1 -1 -1;  1  1 -1; -1  1 -1;
                     -1 -1  1;  1 -1  1;  1  1  1; -1  1  1];
    F0 = [1 2 3 4;  5 6 7 8;  1 2 6 5;  2 3 7 6;  3 4 8 7;  4 1 5 8];

    n = size(centers, 1);
    V = kron(centers, ones(8, 1)) + repmat(V0, n, 1);
    F = repmat(F0, n, 1) + kron(8*(0:n-1)', ones(6, 1));

    h = patch('Vertices', V, 'Faces', F, varargin{:});
end

function printSummary(stable, dK, zoomCell)
    nStable = nnz(stable);
    fprintf('dK = %g\n', dK);
    fprintf('  Gain combinations: %d  (stable %d, unstable %d, %.2f%% stable)\n', ...
            numel(stable), nStable, numel(stable) - nStable, 100*nStable/numel(stable));
    if ~isempty(zoomCell)
        fprintf('  Last stable gains  k*      = [%g, %g, %g]\n', zoomCell(1, :));
        fprintf('  Next zoom cell [k*, k*+dK] = [%g, %g] x [%g, %g] x [%g, %g]\n', zoomCell);
    end
    fprintf('\n');
end
