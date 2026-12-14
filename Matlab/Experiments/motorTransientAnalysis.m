% MOTORTRANSIENTANALYSIS  Identify the rotor pole ar from a measured PWM
%                         step response.
%
% PURPOSE
%   The rotor model of the toolbox is
%
%       dwr = -ar*wr + br*PWM - dr*wr²
%
%   At steady state, PWM = arbr*wr + drbr*wr² with arbr = ar/br and
%   drbr = dr/br. Both ratios come from the static bench-test fit in
%   MOTORSTEADYSTATE (18.5 in propeller):
%
%       drbr = rotor18.par(1),   arbr = rotor18.par(2)
%
%   so only the pole ar is left. It sets the speed of the transient and is
%   identified here from a PWM step, PWM0 -> PWM1 at t = t_step. The
%   measured rotor speed comes from a microphone recording processed by
%   ROTORSPEEDFROMAUDIO.
%
%   For every ar on a grid (with br = ar/arbr and dr = drbr*br) the script
%   simulates the step, starting from the steady state at PWM0, and
%   computes the mean squared error to the measured speed. The ar with the
%   smallest error is the estimate.
%
% OUTPUT
%   Prints ar, br, dr and the mean squared error of the best fit, and
%   plots the measured and simulated rotor speed, the error over the ar
%   grid, and the PWM input.
%
% See also: MOTORSTEADYSTATE, ROTORSPEEDFROMAUDIO, SETEXPERIMENTALPARAMS

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

clear;  clc;  close all;

%% --- Data ---------------------------------------------------------------
% Both helper scripts start with CLEAR, so each one runs inside a local
% function (end of this file) and cannot wipe this workspace.
rotor18        = steadyStateFit();     % static fit, 18.5 in propeller
[t_sim, w_sim] = audioRotorSpeed();    % measured step response
t_sim = t_sim(:);
w_sim = w_sim(:);

drbr = rotor18.par(1);   % dr/br
arbr = rotor18.par(2);   % ar/br

%% --- PWM step -----------------------------------------------------------
PWM0   = 0.088;   % PWM before the step
PWM1   = 0.132;   % PWM after the step
t_step = 0.23;    % step time (s, measured from the start of t_sim)

%% --- Grid search over ar ------------------------------------------------
ar_list    = 3:0.01:10;
error_list = zeros(size(ar_list));
for i = 1:numel(ar_list)
    w = rotorStepResponse(t_sim, ar_list(i), arbr, drbr, PWM0, PWM1, t_step);
    error_list(i) = meanSquaredError(t_sim, w, w_sim);
end

[mse_best, idx_best] = min(error_list);
ar_best = ar_list(idx_best);
br_best = ar_best/arbr;
dr_best = drbr*br_best;

% Responses for the plot: best fit and the two ends of the grid
w_best = rotorStepResponse(t_sim, ar_best,      arbr, drbr, PWM0, PWM1, t_step);
w_low  = rotorStepResponse(t_sim, ar_list(1),   arbr, drbr, PWM0, PWM1, t_step);
w_high = rotorStepResponse(t_sim, ar_list(end), arbr, drbr, PWM0, PWM1, t_step);

%% --- Results ------------------------------------------------------------
fprintf('Steady-state fit (18.5 in):  arbr = %.6e,  drbr = %.6e\n', arbr, drbr);
fprintf('ar  = %.6f\n', ar_best);
fprintf('br  = %.6f\n', br_best);
fprintf('dr  = %.6f\n', dr_best);
fprintf('MSE = %.6f (rad/s)^2\n', mse_best);
if idx_best == 1 || idx_best == numel(ar_list)
    warning('The best ar lies on the edge of the grid; widen ar_list.');
end

%% --- Plots --------------------------------------------------------------
figure('Name', 'Rotor transient fit');

subplot(3,1,1);
plot(t_sim, w_sim, 'k--', 'LineWidth', 1.0);  hold on;
plot(t_sim, w_best, 'LineWidth', 1.5);
plot(t_sim, w_low,  '-.', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
plot(t_sim, w_high, ':',  'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
xlabel('Time (s)');
ylabel('Rotor speed (rad/s)');
legend('Measured (audio)', ...
       sprintf('Model, a_r = %.2f (best)', ar_best), ...
       sprintf('Model, a_r = %.2f', ar_list(1)), ...
       sprintf('Model, a_r = %.2f', ar_list(end)), ...
       'Location', 'southeast');
grid on;

subplot(3,1,2);
plot(ar_list, error_list, 'LineWidth', 1.5);  hold on;
plot(ar_best, mse_best, 'ro');
xlabel('a_r');
ylabel('MSE ((rad/s)^2)');
grid on;

subplot(3,1,3);
PWM = PWM0*ones(size(t_sim));
PWM(t_sim >= t_step) = PWM1;
stairs(t_sim, PWM, 'LineWidth', 1.5);
xlabel('Time (s)');
ylabel('PWM');
ylim([PWM0, PWM1] + [-1, 1]*0.25*(PWM1 - PWM0));
grid on;

%% --- Local functions ----------------------------------------------------

function w = rotorStepResponse(t, ar, arbr, drbr, PWM0, PWM1, t_step)
% Rotor speed at times t for the step PWM0 -> PWM1 at t_step, starting at
% the steady state for PWM0, which the rotor keeps until the step.
% Model: dwr = -ar*wr + br*PWM - dr*wr²  with  br = ar/arbr, dr = drbr*br.
    br = ar/arbr;
    dr = drbr*br;
    w  = steadyRotorSpeed(PWM0, arbr, drbr)*ones(size(t));
    after = t > t_step;
    if any(after)
        opts = odeset('RelTol', 1e-6, 'AbsTol', 1e-6);
        sol  = ode45(@(~, x) -ar*x + br*PWM1 - dr*x.^2, [t_step, t(end)], ...
                     w(1), opts);
        w(after) = deval(sol, t(after));
    end
end

function wr = steadyRotorSpeed(PWM, arbr, drbr)
% Positive root of drbr*wr² + arbr*wr - PWM = 0 (cancellation-free form).
    wr = 2*PWM./(arbr + sqrt(arbr^2 + 4*drbr*PWM));
end

function e = meanSquaredError(t, w, w_meas)
% Squared error averaged over the time span of t (trapezoidal rule).
    e = trapz(t, (w - w_meas).^2)/(t(end) - t(1));
end

function rotor18 = steadyStateFit() %#ok<STOUT>
% Runs MOTORSTEADYSTATE in this function's workspace and returns its
% 18.5 in propeller fit.
    motorSteadyState;
end

function [t_sim, w_sim] = audioRotorSpeed() %#ok<STOUT>
% Runs ROTORSPEEDFROMAUDIO in this function's workspace and returns the
% measured rotor speed.
    rotorSpeedFromAudio;
end
