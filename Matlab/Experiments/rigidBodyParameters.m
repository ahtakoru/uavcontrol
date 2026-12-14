% RIGIDBODYPARAMETERS  Approximate the rigid-body parameters (mass, center
%                      of gravity and inertia) of the experimental UAV.
%
% PURPOSE
%   This script approximates the mass properties of the UAV described at
%
%       https://utadncuav.wordpress.com/
%
%   Each component (frame plates, battery plate, motor holders, arms, arm
%   bases, landing legs and feet, battery, motors, propellers, Pixhawk,
%   GPS and GPS mast) is modeled as a solid box or a solid cylinder of
%   uniform density. The component inertias are combined with the
%   parallel-axis theorem.
%
%   Every component is added with ADDBOX or ADDCYLINDER. These helpers
%   compute its inertia and also store its shape, so the plots show
%   exactly the geometry used in the inertia computation.
%
%   Values marked PLACEHOLDER are estimates that should be replaced with
%   measurements.
%
% COORDINATES AND UNITS
%   Body axes: +x forward, +y right, +z down. Components are placed
%   relative to frame plate 1 and then shifted so that the origin is the
%   Pixhawk center. Masses in kg, lengths and positions in m, inertias in
%   kg·m².
%
% OUTPUT  (in the workspace)
%   uav  - struct with the fields
%            .xl1–.xl4, .yl1–.yl4   rotor moment arms               (m)
%            .p1–.p4                (2×1) rotor positions           (m)
%            .mass                  total mass                      (kg)
%            .rCG                   (3×1) center of gravity         (m)
%            .J                     (3×3) inertia about the CG      (kg·m²)
%            .J_origin              (3×3) inertia about the origin  (kg·m²)
%            .J_principal           (3×3) principal moments (diag)  (kg·m²)
%            .R_principal           (3×3) principal axes (columns)
%   The script also prints a mass-property summary and a component
%   table, and draws the geometry in a 3D figure and, optionally, in four
%   orthographic views. Plot settings are in the plotOpts struct below.
%
% See also: SETEXPERIMENTALPARAMS

% -------------------------------------------------------------------------
% Copyright (c) 2026 Ahmet Taha Koru
% SPDX-License-Identifier: MIT
% -------------------------------------------------------------------------

clear;  clc;

%% --- Plot options -------------------------------------------------------
plotOpts.faceAlpha         = 0.08;  % face transparency (0 = pure wireframe)
plotOpts.nCircle           = 32;    % polygon segments per cylinder end ring
plotOpts.nGeneratrix       = 8;     % axial lines drawn along each cylinder
plotOpts.showPartCG        = false;  % dot at each part's own center
plotOpts.showPartLabels    = false; % name label at every part center
plotOpts.showMotorLabels   = false;  % M1..M4 labels above the motors
plotOpts.showBodyAxes      = true;  % x/y/z triad at the model origin
plotOpts.showPrincipalAxes = true;  % principal axes of inertia through CG
plotOpts.showOrthoViews    = true;  % 2nd figure: top / front / side / iso
plotOpts.view3D            = [-120, 25]; % [az, el] of the main 3D view
                                         % (rear-left, from above)
plotOpts.tickStep          = 0.1;    % grid/tick spacing on x, y, z [m]
plotOpts.showTickLabels    = false;  % hide the tick numbers

% Colors 1–7: MATLAB default palette (same as lines(7)); 8–9: extra colors
matlab_color1 = [0.0000 0.4470 0.7410]; % blue
matlab_color2 = [0.8500 0.3250 0.0980]; % orange
matlab_color3 = [0.9290 0.6940 0.1250]; % yellow
matlab_color4 = [0.4940 0.1840 0.5560]; % purple
matlab_color5 = [0.4660 0.6740 0.1880]; % green
matlab_color6 = [0.3010 0.7450 0.9330]; % light blue
matlab_color7 = [0.6350 0.0780 0.1840]; % dark red
matlab_color8 = [0.4000 0.4000 0.4000]; % dark gray
matlab_color9 = [0.9000 0.4500 0.7000]; % pink

plotOpts.groupColors = { ...
    'Frame plates',  matlab_color1; ...
    'Battery plate', matlab_color1; ...
    'Motor holders', matlab_color3; ...
    'Arms',          matlab_color4; ...
    'Arm bases',     matlab_color4; ...
    'Landing legs',  matlab_color5; ...
    'Landing feet',  matlab_color9; ...
    'Battery',       matlab_color2; ...
    'Pixhawk',       matlab_color7; ...
    'GPS',           matlab_color7; ...
    'Motors',        matlab_color8; ...
    'Propellers',    matlab_color8};

%% --- Rotor geometry (motor centers) -------------------------------------
L = 770e-3/2;  % Center-to-motor distance, based on 770 mm opposing-motor span
uav.xl1 = L*sqrt(2)/2;  uav.xl2 = L*sqrt(2)/2;
uav.xl3 = L*sqrt(2)/2;  uav.xl4 = L*sqrt(2)/2;
uav.yl1 = L*sqrt(2)/2;  uav.yl2 = L*sqrt(2)/2;
uav.yl3 = L*sqrt(2)/2;  uav.yl4 = L*sqrt(2)/2;

uav.p1 = [ uav.xl1;  uav.yl1];
uav.p2 = [-uav.xl2; -uav.yl2];
uav.p3 = [ uav.xl3; -uav.yl3];
uav.p4 = [-uav.xl4;  uav.yl4];
rotorXY = [uav.p1, uav.p2, uav.p3, uav.p4];

% Rotation matrices about the z and x axes (argument in degrees).
Rz = @(a) [cosd(a), -sind(a), 0; ...
           sind(a),  cosd(a), 0; ...
           0,        0,       1];

Rx = @(a) [1, 0,        0; ...
           0, cosd(a), -sind(a); ...
           0, sind(a),  cosd(a)];

% Maps the local cylinder z axis to the global x axis.
Ry90 = [0,0,1; 0,1,0; -1,0,0];

% Each component is stored as (name, group, mass, center, inertia about its
% own center expressed in the UAV reference axes, shape for plotting).
parts = struct('name', {}, 'group', {}, 'mass', {}, 'pos', {}, ...
               'Icm', {}, 'shape', {});

%% --- Frame: two rectangular plates --------------------------------------
m_plate  = 160e-3;  % mass of EACH plate
Lx_plate = 200e-3;
Ly_plate = 200e-3;
Lz_plate = 1e-3;
loc_plate_1 = [0;0;0];
loc_plate_2 = [0;0;30e-3];
dims_plate  = [Lx_plate, Ly_plate, Lz_plate];
parts = addBox(parts, 'Frame plate 1', 'Frame plates', m_plate, ...
               loc_plate_1, dims_plate, eye(3));
parts = addBox(parts, 'Frame plate 2', 'Frame plates', m_plate, ...
               loc_plate_2, dims_plate, eye(3));

%% --- Battery plate ------------------------------------------------------
m_batplate  = 210e-3;
Lx_batplate = 116e-3;
Ly_batplate = 142e-3;
Lz_batplate = 1e-3;
loc_batplate = loc_plate_2 + [0;0;85e-3];
parts = addBox(parts, 'Battery plate', 'Battery plate', m_batplate, ...
               loc_batplate, [Lx_batplate, Ly_batplate, Lz_batplate], eye(3));

%% --- Frame corners (inner ends of the arms) -----------------------------
% Each arm starts at a frame corner and points at its motor. The motor
% holders use these corners for the arm direction. Replace them with
% measured attachment locations if available.
armRootXY = [ Lx_plate/2, -Lx_plate/2,  Lx_plate/2, -Lx_plate/2; ...
              Ly_plate/2, -Ly_plate/2, -Ly_plate/2,  Ly_plate/2];

%% --- Four motor holders (boxes, long side along the arm) ----------------
m_holder  = 35e-3; % EACH
Lx_holder = 40e-3; % width, across the arm
Ly_holder = 80e-3; % length, along the arm
Lz_holder = 15e-3; % thickness
% Holder center is shifted inboard from the motor, along the arm.
% sqrt(2)*Ly_holder*0.25/2 = 14.1 mm along the arm = 10 mm in x and 10 mm in y.
holderInset = sqrt(2)*Ly_holder*0.25/2;
for k = 1:4
    armDir = rotorXY(:,k) - armRootXY(:,k);
    armDir = armDir/norm(armDir);                       % unit vector, root -> motor
    holderCenter = [rotorXY(:,k) - holderInset*armDir; loc_plate_2(3)/2];
    holderAngle  = atan2d(armDir(2), armDir(1)) - 90;   % turns local y onto the arm
    parts = addBox(parts, sprintf('Motor holder %d',k), 'Motor holders', ...
                   m_holder, holderCenter, [Lx_holder, Ly_holder, Lz_holder], ...
                   Rz(holderAngle));
end

%% --- Four arms (solid cylinders from frame corners toward motors) -------
m_arm   = 25e-3; % EACH 50 missing
rad_arm = 12e-3; % assumed OUTER radius (check: is 20 mm a radius or diameter?)
armLength = 190e-3;

% Arm centers: each arm starts at a frame corner and runs armLength along
% the 45 deg diagonal toward its motor. From here on, armRootXY holds the
% arm CENTERS instead of the frame corners.
armRootXY = [ 1, -1,  1, -1; ...
              1, -1, -1,  1];

armRootXY = armRootXY*((armLength/2*sqrt(2)/2) + Lx_plate/2);

armZ = loc_plate_2(3)/2;
for k = 1:4
    delta = rotorXY(:,k) - armRootXY(:,k);
    armAzimuth = atan2d(delta(2),delta(1));
    armCenter = [armRootXY(:,k); armZ];
    % Rotate cylinder axis from local z to radial direction in the xy plane.
    R_arm = Rz(armAzimuth)*Ry90;
    parts = addCylinder(parts, sprintf('Arm %d',k), 'Arms', m_arm, ...
                        armCenter, rad_arm, armLength, R_arm);
end

%% --- Four arm bases (boxes at the inner end of each arm) ----------------
m_armBase  = 50e-3;                      % EACH
Lx_armBase = 36e-3;                      % width, across the arm   (PLACEHOLDER)
Ly_armBase = 20e-3;                      % length, along the arm   (PLACEHOLDER)
Lz_armBase = loc_plate_2(3) - Lz_plate;  % height, fills the gap between the plates
armBaseOffset = 0;   % base center measured from the arm's inner end, + = outboard
% Note: armRootXY holds the arm CENTERS at this point (see arms block).
for k = 1:4
    armDir   = rotorXY(:,k) - armRootXY(:,k);
    armDir   = armDir/norm(armDir);                      % unit vector toward the motor
    armInner = armRootXY(:,k) - armLength/2*armDir;      % inner end of the arm tube
    baseCenter = [armInner + armBaseOffset*armDir; armZ];
    baseAngle  = atan2d(armDir(2), armDir(1)) - 90;      % turns local y onto the arm
    parts = addBox(parts, sprintf('Arm base %d',k), 'Arm bases', ...
                   m_armBase, baseCenter, [Lx_armBase, Ly_armBase, Lz_armBase], ...
                   Rz(baseAngle));
end

%% --- Two landing legs (solid cylinders, tilted about the x axis) --------
m_leg   = 60e-3; % EACH
rad_leg = 10e-3;
legTopY = Ly_plate/2;  legTopZ = 2e-3;    % top end, at the frame plate edge
legBotY = 160e-3;      legBotZ = 290e-3;  % bottom end = foot axis (loc_feet)
for k = 1:2
    s   = 3 - 2*k;                       % +1 for leg 1, -1 for leg 2
    top = [0; s*legTopY; legTopZ];
    bot = [0; s*legBotY; legBotZ];
    legAxis   = bot - top;
    h_leg     = norm(legAxis);
    legTilt   = atan2d(-legAxis(2), legAxis(3)); % Rx(legTilt)*[0;0;1] = legAxis/h_leg
    legCenter = (top + bot)/2;
    parts = addCylinder(parts, sprintf('Landing leg %d',k), 'Landing legs', ...
                        m_leg, legCenter, rad_leg, h_leg, Rx(legTilt));
end

%% --- Two landing feet (horizontal solid cylinders along x) --------------
m_feet   = 65e-3; % EACH
rad_feet = 10e-3;
h_feet   = 290e-3;
loc_feet_1 = [0;  160e-3;290e-3];
loc_feet_2 = [0; -160e-3;290e-3];
parts = addCylinder(parts, 'Landing foot 1', 'Landing feet', m_feet, ...
                    loc_feet_1, rad_feet, h_feet, Ry90); % axis along x
parts = addCylinder(parts, 'Landing foot 2', 'Landing feet', m_feet, ...
                    loc_feet_2, rad_feet, h_feet, Ry90); % axis along x

%% --- Battery (box hanging under the battery plate) ----------------------
m_bat  = 1.4;
Lx_bat = 177e-3;
Ly_bat = 66e-3;
Lz_bat = 58e-3;
loc_bat = loc_batplate - [0;0;Lz_bat/2];
parts = addBox(parts, 'Battery', 'Battery', m_bat, loc_bat, ...
               [Lx_bat, Ly_bat, Lz_bat], eye(3));

%% --- Four motors (solid vertical cylinders) -----------------------------
m_motor   = 200e-3; % EACH
rad_motor = 23.25e-3;
h_motor   = 30e-3;   % ASSUMED
for k = 1:4
    motorCenter = [rotorXY(:,k); -h_motor/2 + Lz_holder/2];
    parts = addCylinder(parts, sprintf('Motor %d',k), 'Motors', m_motor, ...
                        motorCenter, rad_motor, h_motor, eye(3));
end

%% --- Four propellers (thin discs above the motors) ----------------------
% A disc spreads the prop mass over the full rotor disc. For the vehicle
% inertia this is a small effect; the prop mass at the motor location is
% what matters. The disc also shows prop clearance in the plot.
m_prop    = 45e-3;           % EACH (PLACEHOLDER: weigh one prop)
D_prop    = 17*25.4e-3;      % prop diameter (PLACEHOLDER: 17 in)
h_prop    = 5e-3;            % disc thickness (visual / hub height)
propGap   = 5e-3;            % motor top face to prop disc bottom (adapter)
rad_prop  = D_prop/2;
for k = 1:4
    motorTopZ  = (-h_motor/2 + Lz_holder/2) - h_motor/2;   % top face of motor k
    propCenter = [rotorXY(:,k); motorTopZ - propGap - h_prop/2];
    parts = addCylinder(parts, sprintf('Propeller %d',k), 'Propellers', ...
        m_prop, propCenter, rad_prop, h_prop, eye(3));
end

%% --- Pixhawk (box) ------------------------------------------------------
m_pixhawk  = 35e-3;
Lx_pixhawk = 94.5e-3;
Ly_pixhawk = 44.3e-3;
Lz_pixhawk = 17.60e-3;
loc_pixhawk = [0;0;-Lz_pixhawk/2]; % assumed component CENTER
parts = addBox(parts, 'Pixhawk', 'Pixhawk', m_pixhawk, loc_pixhawk, ...
               [Lx_pixhawk, Ly_pixhawk, Lz_pixhawk], eye(3));

%% --- Here4 GPS (solid vertical cylinder in front of the Pixhawk) --------
% CubePilot Here4 manual: size 16 x 68 mm (height x diameter), weight 60 g with cable.
m_gps     = 60e-3;      % includes cable
rad_gps   = 68e-3/2;
h_gps     = 16e-3;
gpsHeight = 95.25e-3;      % GPS bottom face above the top plate (plate top at z = 0, as for Pixhawk)
gpsGap    = 0;          % gap between Pixhawk front face and GPS edge (+ = further forward)
loc_gps = [Lx_pixhawk/2 + gpsGap + rad_gps; 0; -gpsHeight - h_gps/2];
parts = addCylinder(parts, 'Here4 GPS', 'GPS', m_gps, loc_gps, ...
    rad_gps, h_gps, eye(3));

%% --- Here iStand GPS mast (solid vertical cylinder under the GPS) -------
% Height 3.75 in = 95.25 mm (reseller listing). Tube radius and mass are not
% published: 1 oz is one reseller's listed weight (likely a shipping estimate),
% and the radius is a placeholder. Measure both if you can.
m_stand   = 28.35e-3;    % PLACEHOLDER (1 oz)
rad_stand = 5e-3;        % PLACEHOLDER (10 mm diameter tube)
h_stand   = gpsHeight;   % runs from the top plate up to the GPS bottom face
loc_stand = [loc_gps(1); loc_gps(2); -h_stand/2];
parts = addCylinder(parts, 'GPS stand', 'GPS', m_stand, loc_stand, ...
    rad_stand, h_stand, eye(3));

%% --- Aggregate mass properties ------------------------------------------
m_frame = 2*m_plate + m_batplate + 4*m_holder + 4*m_arm + 4*m_armBase ...
          + 2*m_leg + 2*m_feet;
m = m_frame + m_bat + 4*m_motor + 4*m_prop + m_pixhawk + m_gps + m_stand;

newOrigin = loc_pixhawk;
for k = 1:numel(parts)
    parts(k).pos = parts(k).pos - newOrigin;
end

massVector = [parts.mass].';             % N-by-1
positions  = [parts.pos];                % 3-by-N
M = sum(massVector);
r_CG = (positions*massVector)/M;         % 3-by-1

I_origin = zeros(3);  % inertia about the origin (Pixhawk center)
I_CG     = zeros(3);  % inertia about TOTAL UAV CG
for k = 1:numel(parts)
    r = parts(k).pos;
    d = r - r_CG;
    I_origin = I_origin + parts(k).Icm ...
              + parts(k).mass*((r.'*r)*eye(3)-r*r.');
    I_CG = I_CG + parts(k).Icm ...
            + parts(k).mass*((d.'*d)*eye(3)-d*d.');
end
% Remove tiny floating-point asymmetry.
I_origin = (I_origin + I_origin.')/2;
I_CG = (I_CG + I_CG.')/2;

% Principal moments and principal axes (columns of principalAxes).
[principalAxes,D] = eig(I_CG);
[principalMoments,idx] = sort(diag(D));
principalAxes = principalAxes(:,idx);
if det(principalAxes) < 0
    principalAxes(:,1) = -principalAxes(:,1);
end

%% --- Results ------------------------------------------------------------
fprintf('\n========== UAV MASS PROPERTIES ==========\n');
fprintf('Frame mass: %.4f kg\n',m_frame);
fprintf('Total modeled mass: %.4f kg\n',M);
fprintf('Component-sum consistency: %.3e kg\n',M-m);
fprintf('Center of gravity [x; y; z] (m):\n'); disp(r_CG);
fprintf('Inertia about model origin (kg*m^2):\n'); disp(I_origin);
fprintf('Inertia about TOTAL UAV CG (kg*m^2):\n'); disp(I_CG);
fprintf('Principal moments (kg*m^2):\n'); disp(principalMoments);
fprintf('Principal axes (columns, expressed in UAV coordinates):\n');
disp(principalAxes);

componentTable = table(string({parts.name}).',massVector, ...
                       positions(1,:).',positions(2,:).',positions(3,:).', ...
                       'VariableNames',{'Component','Mass_kg','x_m','y_m','z_m'});
disp(componentTable);

% Common names for use in a flight dynamics model:
uav.mass = M;
uav.rCG = r_CG;
uav.J = I_CG;         % inertia about CG, expressed in UAV reference axes
uav.J_origin = I_origin;
uav.J_principal = diag(principalMoments);
uav.R_principal = principalAxes;

%% --- 3D visualization of the approximation geometry ---------------------
fig3D = figure(1001); clf(fig3D);
set(fig3D, 'Name', 'UAV geometry approximation (3D)', 'Color', 'w');
ax3D = axes('Parent', fig3D);
[hLeg, legNames] = drawUAVGeometry(ax3D, parts, r_CG, principalAxes, plotOpts);
view(ax3D, plotOpts.view3D(1), plotOpts.view3D(2));
legend(ax3D, hLeg, legNames, 'Location', 'eastoutside');
% title(ax3D, sprintf(['UAV geometry approximation:  m = %.3f kg,  ' ...
%       'CG = [%.1f, %.1f, %.1f] mm'], M, 1e3*r_CG));
rotate3d(fig3D, 'on');

if plotOpts.showOrthoViews
    figOrtho = figure(1002); clf(figOrtho);
    set(figOrtho, 'Name', 'UAV geometry approximation (orthographic views)', ...
        'Color', 'w');
    orthoOpts = plotOpts;
    orthoOpts.showPrincipalAxes = false;
    orthoOpts.showBodyAxes      = false;
    orthoOpts.showPartCG        = false;
    % [az, el] in the displayed (y- and z-reversed) axes
    orthoViews = {'Top view (from above, nose up)',   [-90, 90]; ...
                  'Front view (from ahead)',          [ 90,  0]; ...
                  'Side view (from the right)',       [  0,  0]; ...
                  'Isometric view',                   plotOpts.view3D};
    for k = 1:size(orthoViews,1)
        axk = subplot(2, 2, k);
        drawUAVGeometry(axk, parts, r_CG, principalAxes, orthoOpts);
        view(axk, orthoViews{k,2}(1), orthoViews{k,2}(2));
        title(axk, orthoViews{k,1});
    end
end

figure(fig3D);   % bring the 3D view to the front (selects its tab when docked)

%% --- Local helper functions ---------------------------------------------
% (script local functions need MATLAB R2016b or later)

function parts = addBox(parts,name,group,mass,pos,dims,R)
% Solid rectangular box. dims = [Lx, Ly, Lz] along the box's LOCAL axes;
% R maps local box axes to UAV axes.
    a = dims(1); b = dims(2); c = dims(3);
    Jlocal = diag(mass/12 * [b^2 + c^2, a^2 + c^2, a^2 + b^2]);
    shape  = struct('type', 'box', 'dims', dims(:).', 'R', R);
    parts  = addPart(parts,name,group,mass,pos,Jlocal,shape);
end

function parts = addCylinder(parts,name,group,mass,pos,radius,len,R)
% Solid circular cylinder with its axis along the LOCAL z axis;
% R maps local cylinder axes to UAV axes.
    Jt     = mass/12*(3*radius^2 + len^2);
    Jlocal = diag([Jt, Jt, mass/2*radius^2]);
    shape  = struct('type', 'cylinder', 'dims', [radius, len], 'R', R);
    parts  = addPart(parts,name,group,mass,pos,Jlocal,shape);
end

function parts = addPart(parts,name,group,mass,pos,Jlocal,shape)
    R = shape.R;
    assert(mass>0, 'Part mass must be positive.');
    assert(all(size(Jlocal)==[3,3]), 'Jlocal must be 3x3.');
    assert(all(size(R)==[3,3]), 'R must be 3x3.');
    item = struct('name',char(name), 'group',char(group), 'mass',mass, ...
                  'pos',pos(:), 'Icm',R*Jlocal*R.', 'shape',shape);
    parts(end+1) = item;
end

function [hLegend, legendNames] = drawUAVGeometry(ax, parts, r_CG, principalAxes, opts)
% Draws every part as a wireframe box/cylinder in axes AX.
% Returns one graphics handle per legend entry plus the entry names.
    hold(ax, 'on');
    groups = unique({parts.group}, 'stable');
    % colors = 1.5*hsv(numel(groups));           % automatic, distinct defaults
    if isfield(opts, 'groupColors')
        for i = 1:size(opts.groupColors, 1)
            j = find(strcmp(groups, opts.groupColors{i,1}), 1);
            if isempty(j)
                warning('groupColors: no parts in group "%s".', opts.groupColors{i,1});
            else
                colors(j,:) = opts.groupColors{i,2};
            end
        end
    end
    hLegend = cell(1, numel(groups));
    allV = zeros(0,3);   % every drawn vertex, used to set the axis limits

    for k = 1:numel(parts)
        p = parts(k);
        g = find(strcmp(groups, p.group), 1);
        c = colors(g,:);
        switch p.shape.type
            case 'box'
                [h, V] = drawBox(ax, p.pos, p.shape.dims, p.shape.R, c, opts);
            case 'cylinder'
                [h, V] = drawCylinder(ax, p.pos, p.shape.dims(1), ...
                                      p.shape.dims(2), p.shape.R, c, opts);
            otherwise
                error('Unknown shape type "%s".', p.shape.type);
        end
        allV = [allV; V]; %#ok<AGROW>
        if isempty(hLegend{g})
            hLegend{g} = h;
        else
            set(h, 'HandleVisibility', 'off');
        end
        if opts.showPartCG
            plot3(ax, p.pos(1), p.pos(2), p.pos(3), '.', 'Color', c, ...
                  'MarkerSize', 12, 'HandleVisibility', 'off');
        end
        if opts.showPartLabels
            text(ax, p.pos(1), p.pos(2), p.pos(3), ['  ' p.name], ...
                 'FontSize', 7, 'Color', c);
        end
        if opts.showMotorLabels
            tok = regexp(p.name, '^Motor (\d+)$', 'tokens', 'once');
            if ~isempty(tok)
                zTop = p.pos(3) - p.shape.dims(2)/2;       % top face (z is down)
                text(ax, p.pos(1), p.pos(2), zTop - 0.02, ['M' tok{1}], ...
                     'FontWeight', 'bold', 'HorizontalAlignment', 'center', ...
                     'Color', c);
            end
        end
    end
    legendNames = groups;

    % Length used for the axis triads (scaled to the vehicle size)
    P = [parts.pos];
    span = max(sqrt(sum((P - r_CG).^2, 1)));
    axisLen = 0.4*span;

    % Total CG
    % hCG = plot3(ax, r_CG(1), r_CG(2), r_CG(3), 'kp', 'MarkerSize', 14, ...
    %             'MarkerFaceColor', [1 0.85 0]);
    % text(ax, r_CG(1), r_CG(2), r_CG(3), '   CG', 'FontWeight', 'bold');
    % hLegend{end+1} = hCG;
    % legendNames{end+1} = 'Total CG';

    % Body axes at the model origin
    if opts.showBodyAxes
        axCol   = [0.85 0 0; 0 0.6 0; 0 0 0.85];
        axNames = {'', '', ''};
        for i = 1:3
            e = zeros(3,1); e(i) = axisLen;
            quiver3(ax, 0, 0, 0, e(1), e(2), e(3), 0, 'Color', axCol(i,:), ...
                    'LineWidth', 2, 'MaxHeadSize', 0.4, 'HandleVisibility', 'off');
            text(ax, 1.12*e(1), 1.12*e(2), 1.12*e(3), axNames{i}, ...
                 'Color', axCol(i,:), 'FontWeight', 'bold');
            allV = [allV; 1.12*e.']; %#ok<AGROW>
        end
    end

    % Principal axes of inertia through the CG
    % if opts.showPrincipalAxes
    %     pc = [0.35 0.35 0.35];
    %     for i = 1:3
    %         e = principalAxes(:,i)*axisLen;
    %         seg = [r_CG - e, r_CG + e];
    %         hP = plot3(ax, seg(1,:), seg(2,:), seg(3,:), '--', 'Color', pc, ...
    %                    'LineWidth', 1.2);
    %         text(ax, seg(1,2), seg(2,2), seg(3,2), sprintf(' e%d', i), 'Color', pc);
    %         allV = [allV; seg.']; %#ok<AGROW>
    %         if i == 1
    %             hLegend{end+1} = hP;
    %             legendNames{end+1} = 'Principal axes (CG)';
    %         else
    %             set(hP, 'HandleVisibility', 'off');
    %         end
    %     end
    % end

    hLegend = [hLegend{:}];   % graphics array, ready for legend()

    % Axes appearance: reversing y and z (a 180 deg rotation about x, not a
    % mirror) draws +z downward while keeping the picture right-handed.
    % NOTE: view(az,el) is then measured in these displayed axes.
    set(ax, 'YDir', 'reverse', 'ZDir', 'reverse');
    % Equal scaling with limits taken from the drawn geometry (+ margin).
    lo = min(allV, [], 1);  hi = max(allV, [], 1);
    pad = 0.05*max(hi - lo);
    xlim(ax, [lo(1)-pad, hi(1)+pad]);
    ylim(ax, [lo(2)-pad, hi(2)+pad]);
    zlim(ax, [lo(3)-pad, hi(3)+pad]);
    daspect(ax, [1 1 1]); grid(ax, 'on'); box(ax, 'on');
    % Ticks (and grid lines) every tickStep, optionally without numbers
    if isfield(opts, 'tickStep')
        lims = [lo - pad; hi + pad];                     % same limits as above
        ticks = @(i) opts.tickStep*(ceil(lims(1,i)/opts.tickStep):floor(lims(2,i)/opts.tickStep));
        set(ax, 'XTick', ticks(1), 'YTick', ticks(2), 'ZTick', ticks(3));
    end
    if isfield(opts, 'showTickLabels') && ~opts.showTickLabels
        set(ax, 'XTickLabel', [], 'YTickLabel', [], 'ZTickLabel', []);
    end
    xlabel(ax, 'x [m]');
    ylabel(ax, 'y [m]');
    zlabel(ax, 'z [m]');
end

function [h, V] = drawBox(ax, center, dims, R, color, opts)
% Wireframe box centered at CENTER, side lengths DIMS along local axes.
    s = dims(:).'/2;
    corners = [-1 -1 -1;  1 -1 -1;  1  1 -1; -1  1 -1; ...
               -1 -1  1;  1 -1  1;  1  1  1; -1  1  1] .* s;
    V = (R*corners.').' + center(:).';
    F = [1 2 3 4; 5 6 7 8; 1 2 6 5; 2 3 7 6; 3 4 8 7; 4 1 5 8];
    h = patch(ax, 'Vertices', V, 'Faces', F, 'EdgeColor', color, ...
              'LineWidth', 1);
    setFaces(h, color, opts.faceAlpha);
end

function [h, V] = drawCylinder(ax, center, radius, len, R, color, opts)
% Wireframe cylinder centered at CENTER, axis along LOCAL z, mapped by R.
    n  = opts.nCircle;
    th = linspace(0, 2*pi, n+1).';  th(end) = [];
    ring = [radius*cos(th), radius*sin(th)];
    Vloc = [ring, -len/2*ones(n,1); ring, len/2*ones(n,1)];
    V = (R*Vloc.').' + center(:).';

    % End rings (with optional translucent caps) -> legend handle
    h = patch(ax, 'Vertices', V, 'Faces', [1:n; n+1:2*n], ...
              'EdgeColor', color, 'LineWidth', 1);
    setFaces(h, color, opts.faceAlpha);

    % Translucent side surface (no edges, so it does not clutter the wireframe)
    if opts.faceAlpha > 0
        k  = (1:n).';  kn = mod(k, n) + 1;
        patch(ax, 'Vertices', V, 'Faces', [k, kn, kn+n, k+n], ...
              'FaceColor', color, 'FaceAlpha', opts.faceAlpha, ...
              'EdgeColor', 'none', 'HandleVisibility', 'off');
    end

    % Axial (generatrix) lines, drawn as one NaN-separated line object
    nG  = min(opts.nGeneratrix, n);
    idx = round(linspace(1, n+1, nG+1));  idx(end) = [];
    nan_ = NaN(nG,1);
    X = [V(idx,1), V(idx+n,1), nan_].';
    Y = [V(idx,2), V(idx+n,2), nan_].';
    Z = [V(idx,3), V(idx+n,3), nan_].';
    plot3(ax, X(:), Y(:), Z(:), '-', 'Color', color, 'LineWidth', 1, ...
          'HandleVisibility', 'off');
end

function setFaces(h, color, faceAlpha)
    if faceAlpha > 0
        set(h, 'FaceColor', color, 'FaceAlpha', faceAlpha);
    else
        set(h, 'FaceColor', 'none');
    end
end