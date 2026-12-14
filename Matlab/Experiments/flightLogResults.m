% FLIGHTLOGRESULTS  Print the control parameters and plot the flight data
%                   of a PX4 flight log.
%
%   Reads a PX4 ULog (.ulg) file, prints the log duration and analysis
%   window, and then
%     1. prints the control parameters stored in the log:
%          - the rate-loop gains (P, I, D, FF, K) of the roll, pitch and
%            yaw axes,
%          - the attitude gains of the same axes, and
%          - the D-term filter cutoff, the thrust model factor, the
%            control allocation method and the airmode setting;
%     2. plots attitude, body rates, local position, the 3-D trajectory,
%        actuator outputs and battery, each estimate against its setpoint
%        where the log has one;
%     3. prints the tracking mean squared error (estimate - setpoint) of
%        the body rates and of roll, pitch and yaw.
%
%   Set logFile and the analysis window [t_i, t_f] (s from log start) in
%   the settings section. The window crops every plot and the error
%   computation. Topics missing from the log are skipped with a message.
%
%   Requires the UAV Toolbox (ulogreader). Parameter values are those at
%   the start of logging; changes made in flight are not included.
%
% See also: SETEXPERIMENTALPARAMS

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

clear;  clc;  close all;

%% --- Settings -----------------------------------------------------------
logFile = 'log_25_2026-12-10-15-40-30.ulg';

t_i = 0;        % analysis window start  (s from log start)
t_f = inf;      % analysis window end    (inf = end of log)

useArmedOnly = true;    % tracking error: only samples while armed

%% --- Open the log -------------------------------------------------------
ulog   = ulogreader(logFile);
params = readParameters(ulog);               % columns: Parameters, Values
t0     = ulog.StartTime;                     % duration since boot; plots use t - t0
dur    = seconds(ulog.EndTime - ulog.StartTime);

if t_f <= t_i, error('t_f (%g s) must be greater than t_i (%g s).', t_f, t_i); end
win = [t_i, t_f];

fprintf('Log      : %s\n', ulog.FileName);
fprintf('Duration : %.1f s\n', dur);
fprintf('Window   : %.1f to %.1f s\n\n', t_i, min(t_f, dur));

axisNames = ["ROLL", "PITCH", "YAW"];

%% --- Parameters: rate gains ---------------------------------------------
terms = ["P", "I", "D", "FF", "K"];

fprintf('Multicopter rate gains\n');
fprintf('  %-6s%9s%9s%9s%9s%9s\n', '', ...
        'Rate_P', 'Rate_I', 'Rate_D', 'Rate_FF', 'Rate_K');
for a = axisNames
    g = arrayfun(@(t) paramValue(params, "MC_" + a + "RATE_" + t), terms);
    fprintf('  %-6s%9g%9g%9g%9g%9g\n', a, g);
end

%% --- Parameters: attitude gains -----------------------------------------
fprintf('\nMulticopter attitude gains\n');
fprintf('  %-6s%9s\n', '', 'Att_P');
for a = axisNames
    fprintf('  %-6s%9g\n', a, paramValue(params, "MC_" + a + "_P"));
end

%% --- Parameters: other --------------------------------------------------
others = { 'IMU_DGYRO_CUTOFF', 'D-term filter cutoff (Hz)'
           'THR_MDL_FAC',      'thrust model factor'
           'CA_METHOD',        'control allocation method'
           'MC_AIRMODE',       'airmode' };

fprintf('\nOther parameters\n');
for k = 1:size(others, 1)
    fprintf('  %-17s = %-6g  %s\n', others{k, 1}, ...
            paramValue(params, others{k, 1}), others{k, 2});
end

%% --- Flight data: load topics -------------------------------------------
% First instance of each topic, cropped to [t_i, t_f]
[tAtt,  att ] = loadTopic(ulog, 'vehicle_attitude',                t0, win);
[tAttS, attS] = loadTopic(ulog, 'vehicle_attitude_setpoint',       t0, win);
[tRate, rate] = loadTopic(ulog, 'vehicle_angular_velocity',        t0, win);
[tRtS,  rtS ] = loadTopic(ulog, 'vehicle_rates_setpoint',          t0, win);
[tPos,  pos ] = loadTopic(ulog, 'vehicle_local_position',          t0, win);
[tPosS, posS] = loadTopic(ulog, 'vehicle_local_position_setpoint', t0, win);
[tAct,  act ] = loadTopic(ulog, 'actuator_outputs',                t0, win);
[tBat,  bat ] = loadTopic(ulog, 'battery_status',                  t0, win);

%% --- Plot: attitude (roll / pitch / yaw in deg), estimate vs setpoint ---
if hasVar(att, 'q')
    eul  = rad2deg(quatToEuler(att.q));
    eulS = [];
    if hasVar(attS, 'q_d'), eulS = rad2deg(quatToEuler(attS.q_d)); end

    names = {'Roll', 'Pitch', 'Yaw'};
    figure('Name', 'Attitude');
    tl = tiledlayout(3, 1, 'TileSpacing', 'compact');
    for k = 1:3
        nexttile; hold on; grid on;
        plot(tAtt, eul(:,k), 'DisplayName', 'estimate');
        if ~isempty(eulS), plot(tAttS, eulS(:,k), '--', 'DisplayName', 'setpoint'); end
        ylabel([names{k} ' [deg]']);
        if k == 1, legend('Location', 'best'); end
    end
    xlabel(tl, 'Time [s]'); title(tl, 'Attitude');
end

%% --- Plot: body rates (deg/s), estimate vs setpoint ---------------------
if hasVar(rate, 'xyz')
    w  = rad2deg(double(rate.xyz));
    wS = [];
    if hasVar(rtS, 'roll')
        wS = rad2deg(double([rtS.roll, rtS.pitch, rtS.yaw]));
    end

    names = {'p (roll rate)', 'q (pitch rate)', 'r (yaw rate)'};
    figure('Name', 'Body rates');
    tl = tiledlayout(3, 1, 'TileSpacing', 'compact');
    for k = 1:3
        nexttile; hold on; grid on;
        plot(tRate, w(:,k), 'DisplayName', 'estimate');
        if ~isempty(wS), plot(tRtS, wS(:,k), '--', 'DisplayName', 'setpoint'); end
        ylabel([names{k} ' [deg/s]']);
        if k == 1, legend('Location', 'best'); end
    end
    xlabel(tl, 'Time [s]'); title(tl, 'Body angular rates');
end

%% --- Plot: local position (North / East / Up) and 3-D trajectory --------
if hasVar(pos, 'x')
    P  = double([pos.x, pos.y, -pos.z]);
    PS = [];
    if hasVar(posS, 'x'), PS = double([posS.x, posS.y, -posS.z]); end

    names = {'North x [m]', 'East y [m]', 'Up -z [m]'};
    figure('Name', 'Position');
    tl = tiledlayout(3, 1, 'TileSpacing', 'compact');
    for k = 1:3
        nexttile; hold on; grid on;
        plot(tPos, P(:,k), 'DisplayName', 'estimate');
        if ~isempty(PS), plot(tPosS, PS(:,k), '--', 'DisplayName', 'setpoint'); end
        ylabel(names{k});
        if k == 1, legend('Location', 'best'); end
    end
    xlabel(tl, 'Time [s]'); title(tl, 'Local position');

    figure('Name', 'Trajectory 3D');
    plot3(P(:,2), P(:,1), P(:,3), 'LineWidth', 1.2); hold on; grid on;
    plot3(P(1,2),   P(1,1),   P(1,3),   'go', 'MarkerFaceColor', 'g', 'DisplayName', 'start');
    plot3(P(end,2), P(end,1), P(end,3), 'rs', 'MarkerFaceColor', 'r', 'DisplayName', 'end');
    axis equal;
    xlabel('East [m]'); ylabel('North [m]'); zlabel('Up [m]');
    title('Trajectory (local frame)');
    legend('path', 'start', 'end', 'Location', 'best');
end

%% --- Plot: actuator outputs (PWM or normalized, per firmware) -----------
if hasVar(act, 'output')
    nOut = 4;
    if hasVar(act, 'noutputs'), nOut = max(1, max(double(act.noutputs))); end
    nOut = min(nOut, size(act.output, 2));

    figure('Name', 'Actuator outputs');
    plot(tAct, double(act.output(:, 1:nOut))); grid on;
    xlabel('Time [s]'); ylabel('Output');
    title('actuator\_outputs');
    legend(compose('ch %d', 1:nOut), 'Location', 'best');
end

%% --- Plot: battery ------------------------------------------------------
if hasVar(bat, 'voltage_v')
    figure('Name', 'Battery');
    yyaxis left;  plot(tBat, double(bat.voltage_v)); ylabel('Voltage [V]');
    if hasVar(bat, 'current_a')
        yyaxis right; plot(tBat, double(bat.current_a)); ylabel('Current [A]');
    end
    grid on; xlabel('Time [s]'); title('Battery');
end

%% --- Tracking mean squared error (estimate - setpoint) ------------------
% The setpoint is held between its samples (zero-order hold) and evaluated
% at the estimate timestamps, over the time span both signals cover.
% Angle errors are wrapped to [-180, 180] deg so yaw crossing +/-180 is
% not counted as a 360 deg error. NaN setpoints (axis not commanded) are
% ignored. The time span is the [t_i, t_f] window set at the top.
[tCm, cm] = loadTopic(ulog, 'vehicle_control_mode', t0);   % uncropped: armed flag over whole log
armedOK   = useArmedOnly && hasVar(cm, 'flag_armed') && numel(tCm) >= 2;
if useArmedOnly && ~armedOK
    fprintf('  (flag_armed not available - using all samples)\n');
end

sigLbl = strings(0, 1);  sigUnit = strings(0, 1);
mseAll = zeros(0, 1);    nAll    = zeros(0, 1);

% Body rates [deg/s]: vehicle_angular_velocity vs vehicle_rates_setpoint
if hasVar(rate, 'xyz') && hasVar(rtS, 'roll')
    wM = rad2deg(double(rate.xyz));
    wC = rad2deg(double([rtS.roll, rtS.pitch, rtS.yaw]));
    [tE, e]  = trackingError(tRate, wM, tRtS, wC, false);
    keep     = sampleMask(tE, armedOK, tCm, cm);
    [mse, n] = maskedMSE(e, keep);

    sigLbl  = [sigLbl;  "roll rate"; "pitch rate"; "yaw rate"];
    sigUnit = [sigUnit; repmat("deg/s", 3, 1)];
    mseAll  = [mseAll;  mse(:)];
    nAll    = [nAll;    n(:)];
else
    fprintf('  (rate estimate or rate setpoint missing - rate MSE skipped)\n');
end

% Attitude [deg]: vehicle_attitude.q vs vehicle_attitude_setpoint.q_d
if hasVar(att, 'q') && hasVar(attS, 'q_d')
    aM = rad2deg(quatToEuler(att.q));
    aC = rad2deg(quatToEuler(attS.q_d));
    [tE, e]  = trackingError(tAtt, aM, tAttS, aC, true);
    keep     = sampleMask(tE, armedOK, tCm, cm);
    [mse, n] = maskedMSE(e, keep);

    sigLbl  = [sigLbl;  "roll"; "pitch"; "yaw"];
    sigUnit = [sigUnit; repmat("deg", 3, 1)];
    mseAll  = [mseAll;  mse(:)];
    nAll    = [nAll;    n(:)];
else
    fprintf('  (attitude estimate or setpoint missing - attitude MSE skipped)\n');
end

if ~isempty(sigLbl)
    rmseAll  = sqrt(mseAll);
    mseTable = table(sigLbl, mseAll, rmseAll, nAll, sigUnit, ...
        'VariableNames', {'Signal', 'MSE', 'RMSE', 'N', 'Unit'});

    winTxt = sprintf('%.1f to %.1f s', t_i, min(t_f, dur));
    if armedOK, winTxt = [winTxt ', armed only']; end

    fprintf('\nTracking error, estimate - setpoint (%s)\n', winTxt);
    fprintf('%-11s %14s %-10s %10s %-6s %8s\n', 'Signal', 'MSE', '', 'RMSE', '', 'N');
    for i = 1:numel(sigLbl)
        if sigUnit(i) == "deg", uSq = "deg^2"; else, uSq = "(" + sigUnit(i) + ")^2"; end
        fprintf('%-11s %14.4f %-10s %10.4f %-6s %8d\n', ...
            sigLbl(i), mseAll(i), uSq, rmseAll(i), sigUnit(i), nAll(i));
    end
    fprintf('\n');
end

%% --- Local functions ----------------------------------------------------

function v = paramValue(params, name)
% Value of parameter NAME, or NaN if the log does not contain it.
    v = params.Values(params.Parameters == name);
    if isempty(v), v = NaN; end
end

function [t, T] = loadTopic(ulog, name, t0, win)
% Return the first instance of a topic as a timetable T, plus its time
% vector t in seconds relative to log start. Empty if the topic is absent.
% Optional win = [t_i t_f] (s from log start) keeps only samples inside it.
    if nargin < 4, win = [-inf, inf]; end
    t = []; T = [];
    topics = string(ulog.AvailableTopics.TopicNames);
    if ~any(topics == name)
        fprintf('  (topic "%s" not in log - skipped)\n', name);
        return
    end
    msg = readTopicMsgs(ulog, 'TopicNames', {name});
    if height(msg) == 0, return; end
    T = msg.TopicMessages{1};                    % row 1 = lowest instance ID
    t = seconds(T.Properties.RowTimes - t0);

    in = t >= win(1) & t <= win(2);
    if ~any(in)
        fprintf('  (topic "%s" has no samples in window - skipped)\n', name);
        t = []; T = [];
        return
    end
    T = T(in, :);
    t = t(in);
end

function tf = hasVar(T, varName)
% True if timetable T is non-empty and contains variable varName.
    tf = ~isempty(T) && ismember(varName, T.Properties.VariableNames);
end

function eul = quatToEuler(q)
% PX4 quaternion [w x y z] (FRD body -> NED) to ZYX Euler [roll pitch yaw], rad.
    q = double(q);
    w = q(:,1); x = q(:,2); y = q(:,3); z = q(:,4);
    roll  = atan2(2*(w.*x + y.*z), 1 - 2*(x.^2 + y.^2));
    pitch = asin(max(-1, min(1, 2*(w.*y - z.*x))));
    yaw   = atan2(2*(w.*z + x.*y), 1 - 2*(y.^2 + z.^2));
    eul = [roll, pitch, yaw];
end

function [tE, e] = trackingError(tMeas, yMeas, tCmd, yCmd, wrapDeg)
% Error yMeas - yCmd at the measurement times that fall inside the command
% time span. The command is zero-order held between its samples.
% wrapDeg = true wraps the error to [-180, 180) (angles in degrees).
    tMeas = double(tMeas(:));
    tCmd  = double(tCmd(:));
    [tCmd, iu] = unique(tCmd);
    yCmd  = double(yCmd(iu, :));

    tE = zeros(0, 1);
    e  = zeros(0, size(yMeas, 2));
    if numel(tCmd) < 2, return; end

    in = tMeas >= tCmd(1) & tMeas <= tCmd(end);
    tE = tMeas(in);
    yC = interp1(tCmd, yCmd, tE, 'previous');
    e  = double(yMeas(in, :)) - yC;
    if wrapDeg, e = mod(e + 180, 360) - 180; end
end

function keep = sampleMask(t, useArmed, tArm, cm)
% Logical mask of samples to use: all of them, or (if requested) only those
% while vehicle_control_mode.flag_armed is true.
    keep = true(size(t));
    if useArmed
        [tArm, iu] = unique(double(tArm(:)));
        armed = double(cm.flag_armed(iu));
        a = interp1(tArm, armed, t, 'previous');  % NaN outside log span
        keep = keep & (a == 1);
    end
end

function [mse, n] = maskedMSE(e, keep)
% Per-column mean square error over kept, non-NaN samples.
    e   = e(keep, :);
    n   = sum(~isnan(e), 1);
    mse = mean(e.^2, 1, 'omitnan');
end
