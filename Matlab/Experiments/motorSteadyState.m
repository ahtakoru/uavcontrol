%% rotorCharacterization.m
% Steady-state rotor identification from static bench-test data.
%
% Rotor speed:      u    = par(1)*wr^2 + par(2)*wr,   u = PWM in [0, 1]
% Thrust / torque:  f    = ct*wr^2
%                   tauz = cd*wr^2
% Data is from https://www.kdedirect.com/products/kde4012xf-400
clear; clc; close all;

%% Bench data (same PWM sweep for both propellers)
PWM = (0.25:0.125:1.00)';

props(1).name = '15.5 in';
props(1).RPM  = [2710; 3570; 4380; 5200; 5910; 6590; 7160];
props(1).f    = [3.98; 7.15; 10.72; 15.23; 19.44; 24.71; 28.99];   % [N]
props(1).tauz = [0.08; 0.14; 0.21; 0.30; 0.38; 0.48; 0.56];        % [N*m]

props(2).name = '18.5 in';
props(2).RPM  = [2360; 3170; 3890; 4620; 5200; 5710; 6110];
props(2).f    = [5.12; 10.44; 15.75; 22.20; 27.45; 33.80; 38.84];  % [N]
props(2).tauz = [0.15; 0.25; 0.37; 0.48; 0.62; 0.76; 0.87];        % [N*m]

%% Fit
for k = 1:numel(props)
    wr     = props(k).RPM*pi/30;                      % [rad/s]
    fit(k) = fitRotor(PWM, wr, props(k).f, props(k).tauz); %#ok<SAGROW>
end
rotor15 = fit(1);  par15 = rotor15.par;
rotor18 = fit(2);  par18 = rotor18.par;

%% Report
for k = 1:numel(props)
    fprintf('\n%s prop\n', props(k).name);
    fprintf('| PWM   | wr [rad/s] | f [N]  | tauz [N*m] |\n');
    fprintf('|-------|------------|--------|------------|\n');
    wr = props(k).RPM*pi/30;
    for i = 1:numel(PWM)
        fprintf('| %.3f | %10.2f | %6.2f | %10.2f |\n', ...
            PWM(i), wr(i), props(k).f(i), props(k).tauz(i));
    end
end



fprintf('\n%-8s %12s %12s %12s %12s %10s\n', 'prop', ...
    'par(1)', 'par(2)', 'ct', 'cd', 'wrErr[%]');
for k = 1:numel(fit)
    fprintf('%-8s %12.4e %12.4e %12.4e %12.4e %10.2f\n', ...
        props(k).name, fit(k).par(1), fit(k).par(2), fit(k).ct, fit(k).cd, ...
        100*fit(k).wrErr);
end


%% Plot: data (stems) vs. fitted model (lines), one column per prop
uu     = linspace(0, 1, 200)';
labels = {'\omega_r [rad/s]', 'f [N]', '\tau_z [N\cdotm]'};

figure('Name', 'Rotor static fit');
for k = 1:numel(fit)
    wm    = rotorSpeed(uu, fit(k).par);
    meas  = {props(k).RPM*pi/30, props(k).f, props(k).tauz};
    model = {wm, fit(k).ct*wm.^2, fit(k).cd*wm.^2};
    for j = 1:3
        subplot(3, 2, 2*(j - 1) + k);
        stem(PWM, meas{j}); hold on; grid on;
        plot(uu, model{j}, 'LineWidth', 1.2);
        xlim([0 1]);
        ylabel(labels{j});
        if j == 1, title(props(k).name); end
        if j == 3, xlabel('PWM [-]'); end
    end
end

clearvars -except rotor15 rotor18

%% Local functions
function fit = fitRotor(u, wr, f, tauz)
% Least-squares fits of the steady-state rotor model. All models pass
% through the origin, so no (0, 0) padding is needed.
w2 = wr.^2;

fit.par = [w2, wr] \ u;     % u    = par(1)*wr^2 + par(2)*wr
fit.ct  = w2 \ f;           % f    = ct*wr^2
fit.cd  = w2 \ tauz;        % tauz = cd*wr^2

fit.wrErr = max(abs(rotorSpeed(u, fit.par) - wr)./wr);   % max relative error
end

function wr = rotorSpeed(u, par)
% Positive root of par(1)*wr^2 + par(2)*wr - u = 0 (cancellation-free form).
wr = 2*u./(par(2) + sqrt(par(2)^2 + 4*par(1)*u));
end

