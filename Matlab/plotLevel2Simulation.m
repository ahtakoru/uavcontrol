function plotLevel2Simulation(t, p, v, q, w, wr, z, wf, alpha, uav, qd, T)
% PLOTLEVEL2  Plot the results of a Level-2 attitude control simulation.
%
%   plotLevel2(t, p, v, q, w, wr, z, wf, alpha, uav, qd, T)
%
%   Produces a 2x2 tiled figure:
%       (1) attitude quaternion q
%       (2) body angular rate w together with the desired rate wd
%       (3) rotor speeds wr
%       (4) commanded PWM
%
%   NOTE ON EXTRA ARGUMENTS
%   wd and PWM are internal signals of the closed-loop ODE and are NOT part
%   of the SIMULATELEVEL2 output. They are reconstructed here from the
%   logged states using the same control law, which requires uav, qd and T.
%   These must be the identical values passed to SIMULATELEVEL2, otherwise
%   the reconstructed signals will not match the ones that actually drove
%   the simulation.
%
% INPUT
%   t      - (N×1)  time vector                (s)
%   p      - (N×3)  position trajectory        (m)      [unused]
%   v      - (N×3)  velocity trajectory        (m/s)    [unused]
%   q      - (N×4)  quaternion trajectory      (—)
%   w      - (N×3)  angular rate trajectory    (rad/s)
%   wr     - (N×4)  rotor speed trajectory     (rad/s)
%   z      - (N×3)  integrator trajectory      (rad)
%   wf     - (N×3)  filtered rate trajectory   (rad/s)  [unused]
%   alpha  - (N×3)  angular acceleration       (rad/s²)
%   uav    - UAV parameter struct (see SETDEFAULTPARAMS)
%   qd     - (4×1)  desired attitude quaternion
%   T      - collective thrust command  (N)
%
% EXAMPLE
%   uav     = setDefaultParams();
%   qd      = [1; 0; 0; 0];
%   x2_init = [zeros(6,1); 1; 0.2; 0; 0; zeros(16,1)];
%   [t, p, v, q, w, wr, z, wf, alpha] = simulateLevel2(uav, [0 10], x2_init, qd, 0.5);
%   plotLevel2(t, p, v, q, w, wr, z, wf, alpha, uav, qd, T);
%
% See also: SIMULATELEVEL2, SETDEFAULTPARAMS, QUATERNIONTOOLS

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

    %#ok<*INUSD>   % p, v, wf are accepted for interface symmetry

    N = numel(t);

    %% --- Reconstruct wd and PWM from the logged states -------------------
    qd = qd(:) / norm(qd(:));

    wd  = zeros(N, 3);
    PWM = zeros(N, 4);

    for k = 1:N
        qk = q(k,:).';
        qk = qk / norm(qk);

        % Level 2: attitude error -> desired body rate
        qe  = QuaternionTools.multiplication(QuaternionTools.inverse(qd), qk);
        wdk = -uav.Kpq * QuaternionTools.sign(qe(1)) * QuaternionTools.imag(qe);
        wdk = min(max(wdk, -uav.wdmax), uav.wdmax);
        wd(k,:) = wdk.';

        % Level 1: angular rate PID -> torque command
        tau_x = -uav.kp_wx*(w(k,1) - wdk(1)) - uav.ki_wx*z(k,1) - uav.kd_wx*alpha(k,1);
        tau_y = -uav.kp_wy*(w(k,2) - wdk(2)) - uav.ki_wy*z(k,2) - uav.kd_wy*alpha(k,2);
        tau_z = -uav.kp_wz*(w(k,3) - wdk(3)) - uav.ki_wz*z(k,3) - uav.kd_wz*alpha(k,3);

        pwmk     = uav.M * [tau_x; tau_y; tau_z; T];
        PWM(k,:) = min(max(pwmk, 0), 1).';
    end

    %% --- Figure setup ----------------------------------------------------
    figure('Name', 'Level-2 Simulation Results', 'Color', 'w');
    tl = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, 'Level-2 Attitude Control Simulation');

    c3 = lines(3);      % colour order for 3-component signals
    c4 = lines(4);      % colour order for 4-component signals
    ax = gobjects(4,1);

    %% --- (1) Quaternion --------------------------------------------------
    ax(1) = nexttile; hold on; grid on; box on;
    for i = 1:4
        plot(t, q(:,i), 'LineWidth', 1.4, 'Color', c4(i,:));
    end
    yline(0, 'k:', 'HandleVisibility', 'off');
    ylabel('$q$', 'Interpreter', 'latex');
    title('Attitude quaternion');
    legend({'$q_0$', '$q_1$', '$q_2$', '$q_3$'}, ...
           'Interpreter', 'latex', 'Location', 'best', 'NumColumns', 4);

    %% --- (2) Angular rate and desired angular rate -----------------------
    ax(2) = nexttile; hold on; grid on; box on;
    hw  = gobjects(3,1);
    hwd = gobjects(3,1);
    for i = 1:3
        hw(i)  = plot(t, w(:,i),  '-',  'LineWidth', 1.4, 'Color', c3(i,:));
    end
    for i = 1:3
        hwd(i) = plot(t, wd(:,i), '--', 'LineWidth', 1.2, 'Color', c3(i,:));
    end
    ylabel('$\omega$ (rad/s)', 'Interpreter', 'latex');
    title('Angular rate vs. desired angular rate');
    legend([hw; hwd], ...
           {'$\omega_x$', '$\omega_y$', '$\omega_z$', ...
            '$\omega_{d,x}$', '$\omega_{d,y}$', '$\omega_{d,z}$'}, ...
           'Interpreter', 'latex', 'Location', 'best', 'NumColumns', 2);

    %% --- (3) Rotor speeds ------------------------------------------------
    ax(3) = nexttile; hold on; grid on; box on;
    for i = 1:4
        plot(t, wr(:,i), 'LineWidth', 1.4, 'Color', c4(i,:));
    end
    xlabel('Time (s)');
    ylabel('$\omega_r$ (rad/s)', 'Interpreter', 'latex');
    title('Rotor speeds');
    legend({'$\omega_{r,1}$', '$\omega_{r,2}$', '$\omega_{r,3}$', '$\omega_{r,4}$'}, ...
           'Interpreter', 'latex', 'Location', 'best', 'NumColumns', 2);

    %% --- (4) PWM ---------------------------------------------------------
    ax(4) = nexttile; hold on; grid on; box on;
    for i = 1:4
        plot(t, PWM(:,i), 'LineWidth', 1.4, 'Color', c4(i,:));
    end
    yline(0, 'k:', 'HandleVisibility', 'off');
    yline(1, 'k:', 'HandleVisibility', 'off');
    ylim([-0.05, 1.05]);
    xlabel('Time (s)');
    ylabel('PWM (—)');
    title('Commanded PWM (saturated)');
    legend({'$u_1$', '$u_2$', '$u_3$', '$u_4$'}, ...
           'Interpreter', 'latex', 'Location', 'best', 'NumColumns', 2);

    %% --- Common axis settings -------------------------------------------
    linkaxes(ax, 'x');
    xlim(ax(1), [t(1), t(end)]);

end