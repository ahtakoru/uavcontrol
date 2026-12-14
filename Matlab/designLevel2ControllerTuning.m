function designLevel2ControllerTuning(uav)
% DESIGNLEVEL2CONTROLLERTUNING  Interactive GUI for Level-2 attitude gain tuning.
%
%   designLevel2ControllerTuning(uav)
%
%   Launches a graphical interface for tuning the Level-2 attitude
%   (quaternion) proportional gains kp_q1, kp_q2, kp_q3 and visualizing the
%   closed-loop eigenvalues of Ac1c2 (19x19, closed Level-1 / closed
%   Level-2) at three collective-thrust levels. The Level-1 angular-rate
%   gains already stored in UAV (Kpw, Kiw, Kdw) are held fixed.
%
% OPERATING CONDITIONS (one per eigenvalue plot)
%   LINEARIZEDMATRICESLEVEL2 linearizes at wd = 0, qe = 0, so only the
%   collective thrust changes between plots:
%   1. T = Tmin
%   2. T = Thover
%   3. T = Tmax
%
% USAGE
%   - Edit the three gain boxes (kp_q1, kp_q2, kp_q3).
%   - Press "Update Gains" to apply gains and refresh all eigenvalue plots.
%     The applied gains are also printed to the Command Window.
%   - Edit plot settings and press "Update View" to adjust axis limits and
%     overlay target damping / decay lines.
%   - The default view is zoomed on the slow attitude poles. Widen X/Y
%     limits (or use the toolbar zoom) to see the fast Level-1 poles.
%
% STABILITY LABEL
%   Each title reports STABLE, MARGINAL (n) or UNSTABLE (n), plus the
%   slowest decay rate and the smallest damping ratio among the strictly
%   stable eigenvalues. Eigenvalues with |Re| below a small tolerance count
%   as marginal. Marginal and unstable eigenvalues are circled in red.
%
% DEPENDENCIES
%   COMPUTEMINTHRUST, COMPUTEMAXTHRUST, LINEARIZEDMATRICESLEVEL2,
%   COMPUTELEVEL1EQPOINT (called by LINEARIZEDMATRICESLEVEL2)
%
% See also: DESIGNLEVEL1CONTROLLERTUNING, LINEARIZEDMATRICESLEVEL2,
%           SETDEFAULTPARAMS

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

    %% --- Initialization -------------------------------------------------
    uav.Tmin = computeMinThrust(uav, 60) + 0.1;
    uav.Tmax = computeMaxThrust(uav, 60);
    uav.Kpq  = diag([uav.kp_q1, uav.kp_q2, uav.kp_q3]);

    %% --- Operating condition definitions --------------------------------
    %   {label, T}
    conditions = {
        'T_{min}',    uav.Tmin   ;
        'T_{hover}',  uav.Thover ;
        'T_{max}',    uav.Tmax   ;
    };

    nCond = size(conditions, 1);

    %% --- Default view settings ------------------------------------------
    %   Zoomed on the attitude poles; Level-1 poles lie much further left.
    viewSettings.xlim        = [-30,  2 ];
    viewSettings.ylim        = [-20, 20 ];
    viewSettings.damping     = 0.707;
    viewSettings.decay       = 0.1;
    viewSettings.showDamping = true;
    viewSettings.showDecay   = true;

    % Colors
    cStable   = [0.10, 0.55, 0.10];
    cMarginal = [0.85, 0.50, 0.00];
    cUnstable = [0.80, 0.10, 0.10];
    cDecay    = [0.80, 0.40, 0.00];
    cDamping  = [0.70, 0.10, 0.70];

    %% --- Figure layout --------------------------------------------------
    fig = figure('Name',        'Level-2 Gain Tuning', ...
                 'NumberTitle', 'off',                  ...
                 'Position',    [80, 80, 1500, 540],    ...
                 'ToolBar',     'figure',               ...
                 'Resize',      'on');

    % =====================================================================
    % Left panel: gain controls
    % =====================================================================
    ctrlPanel = uipanel(fig,                     ...
        'Title',      'Attitude Gains',          ...
        'FontSize',   11,                         ...
        'FontWeight', 'bold',                     ...
        'Position',   [0.01, 0.01, 0.13, 0.98]);

    gainNames    = {'kp\_q1', 'kp\_q2', 'kp\_q3'};
    gainFields   = {'kp_q1',  'kp_q2',  'kp_q3'};
    gainDefaults = [uav.kp_q1, uav.kp_q2, uav.kp_q3];

    nGains    = numel(gainNames);
    rowH      = 0.082;
    topStart  = 0.90;
    gainBoxes = gobjects(nGains, 1);

    for k = 1:nGains
        yPos = topStart - (k - 1) * rowH;
        uicontrol(ctrlPanel,                              ...
            'Style',               'text',               ...
            'String',              gainNames{k},          ...
            'Units',               'normalized',          ...
            'Position',            [0.04, yPos, 0.52, 0.06], ...
            'HorizontalAlignment', 'left',               ...
            'FontSize',            10);
        gainBoxes(k) = uicontrol(ctrlPanel,              ...
            'Style',    'edit',                          ...
            'String',   num2str(gainDefaults(k), '%g'),  ...
            'Units',    'normalized',                    ...
            'Position', [0.56, yPos, 0.40, 0.06],       ...
            'FontSize', 10);
    end

    uicontrol(ctrlPanel,                          ...
        'Style',           'pushbutton',          ...
        'String',          'Update Gains',        ...
        'Units',           'normalized',          ...
        'Position',        [0.08, 0.02, 0.84, 0.08], ...
        'FontSize',        11,                    ...
        'FontWeight',      'bold',                ...
        'BackgroundColor', [0.2, 0.6, 0.2],      ...
        'ForegroundColor', 'white',               ...
        'Callback',        @onUpdateGains);

    % =====================================================================
    % View settings panel
    % =====================================================================
    viewPanel = uipanel(fig,                      ...
        'Title',      'Plot Settings',            ...
        'FontSize',   11,                         ...
        'FontWeight', 'bold',                     ...
        'Position',   [0.15, 0.01, 0.13, 0.98]);

    viewLabels   = {'X min', 'X max', 'Y min', 'Y max', ...
                    'Target Damping', 'Target Decay'};
    viewDefaults = [viewSettings.xlim(1), viewSettings.xlim(2), ...
                    viewSettings.ylim(1), viewSettings.ylim(2), ...
                    viewSettings.damping, viewSettings.decay];

    nView     = numel(viewLabels);
    viewBoxes = gobjects(nView, 1);

    for k = 1:nView
        yPos = topStart - (k - 1) * rowH;
        uicontrol(viewPanel,                              ...
            'Style',               'text',               ...
            'String',              viewLabels{k},         ...
            'Units',               'normalized',          ...
            'Position',            [0.04, yPos, 0.56, 0.06], ...
            'HorizontalAlignment', 'left',               ...
            'FontSize',            10);
        viewBoxes(k) = uicontrol(viewPanel,              ...
            'Style',    'edit',                          ...
            'String',   num2str(viewDefaults(k), '%g'),  ...
            'Units',    'normalized',                    ...
            'Position', [0.60, yPos, 0.36, 0.06],       ...
            'FontSize', 10);
    end

    % Checkboxes: enable/disable overlays
    dampingCheck = uicontrol(viewPanel,                   ...
        'Style',    'checkbox',                           ...
        'String',   'Show damping cone',                  ...
        'Value',    viewSettings.showDamping,             ...
        'Units',    'normalized',                         ...
        'Position', [0.04, topStart - nView*rowH, 0.92, 0.06], ...
        'FontSize', 9);

    decayCheck = uicontrol(viewPanel,                     ...
        'Style',    'checkbox',                           ...
        'String',   'Show decay line',                    ...
        'Value',    viewSettings.showDecay,               ...
        'Units',    'normalized',                         ...
        'Position', [0.04, topStart - (nView+1)*rowH, 0.92, 0.06], ...
        'FontSize', 9);

    uicontrol(viewPanel,                          ...
        'Style',           'pushbutton',          ...
        'String',          'Update View',         ...
        'Units',           'normalized',          ...
        'Position',        [0.08, 0.02, 0.84, 0.08], ...
        'FontSize',        11,                    ...
        'FontWeight',      'bold',                ...
        'BackgroundColor', [0.2, 0.4, 0.7],      ...
        'ForegroundColor', 'white',               ...
        'Callback',        @onUpdateView);

    % =====================================================================
    % Eigenvalue plot axes: 1 row x 3 columns (Tmin | Thover | Tmax)
    % =====================================================================
    plotAxes = gobjects(nCond, 1);
    leftOff  = 0.30;
    plotW    = (1 - leftOff - 0.01) / nCond;

    for k = 1:nCond
        plotAxes(k) = axes(fig,                               ...
            'Units',    'normalized',                         ...
            'Position', [leftOff + (k-1)*plotW + 0.025,      ...
                         0.11, plotW - 0.035, 0.76]);  %#ok<LAXES>
        hold(plotAxes(k), 'on');
        grid(plotAxes(k), 'on');
        xlabel(plotAxes(k), 'Real');
        ylabel(plotAxes(k), 'Imag');
    end

    %% --- Initial render -------------------------------------------------
    printGains();
    updatePlots();

    % =====================================================================
    % Callbacks
    % =====================================================================
    function onUpdateGains(~, ~)
        % Validate all entries first so a bad entry leaves uav untouched.
        vals = zeros(nGains, 1);
        for j = 1:nGains
            vals(j) = str2double(gainBoxes(j).String);
            if isnan(vals(j))
                uiwait(msgbox( ...
                    sprintf('Invalid value for %s — please enter a number.', gainFields{j}), ...
                    'Input Error', 'error'));
                return;
            end
            if vals(j) <= 0
                uiwait(msgbox( ...
                    sprintf('%s must be strictly positive (got %.4g).', gainFields{j}, vals(j)), ...
                    'Input Error', 'error'));
                return;
            end
        end

        for j = 1:nGains
            uav.(gainFields{j}) = vals(j);
        end
        uav.Kpq = diag([uav.kp_q1, uav.kp_q2, uav.kp_q3]);

        printGains();
        updatePlots();
    end

    function onUpdateView(~, ~)
        vals = zeros(nView, 1);
        for j = 1:nView
            vals(j) = str2double(viewBoxes(j).String);
            if isnan(vals(j))
                uiwait(msgbox( ...
                    sprintf('Invalid value for %s.', viewLabels{j}), ...
                    'Input Error', 'error'));
                return;
            end
        end
        if vals(1) >= vals(2) || vals(3) >= vals(4)
            uiwait(msgbox('Axis limits must satisfy min < max.', ...
                'Input Error', 'error'));
            return;
        end
        if vals(5) <= 0 || vals(5) > 1
            uiwait(msgbox('Target damping must lie in (0, 1].', ...
                'Input Error', 'error'));
            return;
        end

        viewSettings.xlim        = [vals(1), vals(2)];
        viewSettings.ylim        = [vals(3), vals(4)];
        viewSettings.damping     = vals(5);
        viewSettings.decay       = vals(6);
        viewSettings.showDamping = logical(dampingCheck.Value);
        viewSettings.showDecay   = logical(decayCheck.Value);
        updatePlots();
    end

    % =====================================================================
    % Helpers
    % =====================================================================
    function printGains()
        fprintf('Level-2 gains: kp_q1 = %g, kp_q2 = %g, kp_q3 = %g\n', ...
            uav.kp_q1, uav.kp_q2, uav.kp_q3);
    end

    % =====================================================================
    % Core plot update
    % =====================================================================
    function updatePlots()
        for k = 1:nCond
            T     = conditions{k, 2};
            label = sprintf('%s = %.3f', conditions{k, 1}, T);
            ax    = plotAxes(k);
            cla(ax);
            hold(ax, 'on');

            try
                [~, ~, ~, ~, ~, ~, ~, ~, Ac] = linearizedMatricesLevel2(uav, T);
                ev = eig(Ac);

                % --- Overlays (drawn first so eigenvalues sit on top) ----
                xline(ax, 0, 'k--', 'LineWidth', 0.8);

                if viewSettings.showDecay
                    xline(ax, -viewSettings.decay,  ...
                        'Color',     cDecay,         ...
                        'LineStyle', '--',           ...
                        'LineWidth', 1.2,            ...
                        'Label', sprintf('\\sigma = %.3f', viewSettings.decay), ...
                        'LabelVerticalAlignment', 'bottom');
                end

                if viewSettings.showDamping
                    zeta  = viewSettings.damping;
                    % On the constant-zeta line |Im|/|Re| = sqrt(1-zeta^2)/zeta
                    slope = sqrt(1 - zeta^2) / zeta;
                    rMax  = 2 * max(abs([viewSettings.xlim, viewSettings.ylim]));
                    xPts  = [0, -rMax];
                    plot(ax, xPts,  slope * (-xPts), ...
                        'Color', cDamping, 'LineStyle', '--', 'LineWidth', 1.2);
                    plot(ax, xPts, -slope * (-xPts), ...
                        'Color', cDamping, 'LineStyle', '--', 'LineWidth', 1.2);
                    % Admissible region: damping >= zeta
                    fill(ax, [0, -rMax, -rMax, 0], ...
                             [0,  slope*rMax, -slope*rMax, 0], cDamping, ...
                        'FaceAlpha', 0.06, 'EdgeColor', 'none');
                    text(ax, mean(viewSettings.xlim) * 0.6, 0, ...
                        sprintf('\\zeta = %.3f', zeta), ...
                        'Color', cDamping, 'FontSize', 8, ...
                        'HorizontalAlignment', 'center');
                end

                % --- Eigenvalues -----------------------------------------
                tol    = 1e-6 * max(1, norm(Ac, 1));
                isStab = real(ev) < -tol;
                isUnst = real(ev) >  tol;
                isMarg = ~isStab & ~isUnst;

                plot(ax, real(ev), imag(ev), 'b.', 'MarkerSize', 16);
                if any(~isStab)
                    plot(ax, real(ev(~isStab)), imag(ev(~isStab)), 'o', ...
                        'Color', cUnstable, 'MarkerSize', 9, 'LineWidth', 1.2);
                end

                % --- Stability label and design metrics ------------------
                if any(isUnst)
                    labelColor = cUnstable;
                    labelStr   = sprintf('UNSTABLE (%d)', nnz(isUnst));
                elseif any(isMarg)
                    labelColor = cMarginal;
                    labelStr   = sprintf('MARGINAL (%d)', nnz(isMarg));
                else
                    labelColor = cStable;
                    labelStr   = 'STABLE';
                end

                if any(isStab)
                    evS       = ev(isStab);
                    sigmaMin  = -max(real(evS));
                    zetaMin   = min(-real(evS) ./ abs(evS));
                    metricStr = sprintf('\\sigma_{min} = %.3f,   \\zeta_{min} = %.3f', ...
                                        sigmaMin, zetaMin);
                else
                    metricStr = 'no strictly stable eigenvalues';
                end

                title(ax, {sprintf('%s  [%s]', label, labelStr), metricStr}, ...
                    'Color', labelColor, 'FontSize', 10);

            catch ME
                title(ax, sprintf('%s  [ERROR]', label), ...
                    'Color', cUnstable, 'FontSize', 10);
                warning('designLevel2ControllerTuning:plotError', ...
                    'Condition %d: %s', k, ME.message);
            end

            xlim(ax, viewSettings.xlim);
            ylim(ax, viewSettings.ylim);
            xlabel(ax, 'Real');
            ylabel(ax, 'Imag');
            grid(ax, 'on');
            drawnow;
        end
    end

end