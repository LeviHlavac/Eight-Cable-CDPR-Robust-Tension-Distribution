% Robust Tension Distribution for an 8 cable CDPR 
% To support a masters capstone project at the University of Minnesota for Robotics
% Supported by the ARDC lab and Professor Ryan Caverly

clear
clc
close all

%% CDPR Geometry %%

H1 = [-7.20, -5.44, 5.39];  H2 = [-7.48, -5.15, 5.40];
H3 = [-7.41,  5.19, 5.40];  H4 = [-7.12,  5.47, 5.41];
H5 = [ 7.22,  5.37, 5.41];  H6 = [ 7.51,  5.08, 5.42];
H7 = [ 7.43, -5.26, 5.39];  H8 = [ 7.14, -5.54, 5.40];
robot.hinges = [H1;H2;H3;H4;H5;H6;H7;H8];

P1 = [ 0.503,-0.493, 0.000]; P2 = [-0.510, 0.351, 0.998];
P3 = [-0.503,-0.270, 0.000]; P4 = [ 0.496, 0.356, 1.000];
P5 = [-0.503, 0.493, 0.000]; P6 = [ 0.500,-0.340, 0.999];
P7 = [ 0.502, 0.275,-0.001]; P8 = [-0.505,-0.346, 0.998];
robot.attach = [P1;P2;P3;P4;P5;P6;P7;P8];

robot.cg0 = [0, 0, 0]';     % payload nominal CG offset (payload frame)
robot.d   = 0.02855;        % hinge-axis -> wheel offset (m)
robot.rp  = 0.0508;         % pulley radius (m)

% Payload properties
mass = 3.3;  % kg
g    = 9.81; % m/s^2

% Cable tension bounds
T_min = 10*ones(8,1);
T_max = 100*ones(8,1);


%% Uncertainty Model %%

hinge_bound  = 0.006;   % [m] mounting tolerance of every hinge
attach_bound = 0.02;    % [m] carabiner-on-eyebolt play of every attachment point
cg_bound     = 0.006;   % [m] CG tolerance

scales = [1 2 3 4 6];   % all three bounds are multiplied by each scale

% ball radius of the 17 uncertain points: 8 hinges, 8 attachment points, 1 CG
radius0 = [hinge_bound*ones(8,1); attach_bound*ones(8,1); cg_bound];


%% LP Weights %%

lp.T_min = T_min;
lp.T_max = T_max;
lp.c_T   = 1;              % weight on sum(T)
lp.c_s   = 10;             % reward on the margin s above T_min
lp.c_u   = 5;              % penalty on every cable below T_ref
lp.T_ref = T_min + 10;     % N
lp.w_z   = ones(6,1);      % weights on the residual axes [Fx Fy Fz Mx My Mz], kappa = 1 m so N and Nm count equally
lp.options = optimoptions('linprog', 'Display', 'none');   % solver options, made once because this is slow

c_list = [1 3 10 30 50 100 300 1000];   % residual weights c tried in the robust LP
c_main = 50;                            % main robust LP, chosen before the sweep
c_alt  = 10;                            % second value reported, chosen after looking at the sweep


%% Monte Carlo design space %%

mc.n_poses  = 150;                        % poses in each study
mc.n_geom   = 100;                        % random true geometries per pose and scale
mc.pos_lo   = [-3, -3, 3.0];              % m, payload position bounds
mc.pos_hi   = [ 3,  3, 4.0];
mc.eul_max  = deg2rad([10, 10, 20]);      % rad, euler angles sampled in +/- this
mc.w_center = [0, 0, mass*g, 0, 0, 0];    % hanging payload wrench
mc.w_dev    = [10, 10, 10, 2, 2, 2];      % +/- deviation about w_center (N, Nm)


%% Output folder %%

if ~exist('figures', 'dir')
    mkdir('figures')
end


%% Study 1: geometric tolerances %%
% the LPs and the true robot both have the pulley model, the hinges, attachment points and CG are uncertain

rng(1)
s1 = study_tolerances(robot, lp, mc, radius0, scales, c_list);


%% Study 2: no pulley model %%
% the LPs use cables leaving from the hinge points, the true robot has swivelling pulleys

rng(2)
fprintf('measuring the pulley ranges ...\n')
ranges = pulley_ranges(robot, mc, 20000, 1);    % 20000 random poses + 64 corners, padded by 1 deg because
                                                % the sampled poses can miss the true extremes
s2 = study_no_pulley(robot, lp, mc, ranges, c_list, c_main);

save('robust_lp_results.mat', 's1', 's2', 'ranges')


%% Results %%

print_summary(s1, s2, ranges, scales, c_list, c_main)
print_paper_numbers(s1, s2, lp, scales, c_list, c_main, c_alt)


%% Figures %%
% every plot is saved to the figures folder

plot_robot(robot, mc)
plot_study1(s1, lp, scales, c_list, c_main, c_alt)
plot_study2(s2, c_list, c_main)


%%% ======================= FUNCTIONS ======================= %%%

%% ---- kinematics ---- %%

function CPO = compute_rotation_matrix(orientation)
    % 3-2-1 direction cosine matrix (world -> payload), its transpose rotates payload -> world
    t1=orientation(1); t2=orientation(2); t3=orientation(3);
    c1=cos(t1); c2=cos(t2); c3=cos(t3);
    s1=sin(t1); s2=sin(t2); s3=sin(t3);
    line_1 = [c2*c3, c2*s3, -s2];
    line_2 = [s1*s2*c3-c1*s3, s1*s2*s3+c1*c3, s1*c2];
    line_3 = [c1*s2*c3+s1*s3, c1*s2*s3-s1*c3, c1*c2];
    CPO = [line_1; line_2; line_3];
end

function anchor = compute_dynamic_anchor(hinge, attach_world, d_offset, r_pulley)
    % point where the cable leaves the pulley wheel
    delta = attach_world - hinge;
    horiz = hypot(delta(1), delta(2));
    phi   = atan2(delta(2), delta(1));
    alpha = atan2(max(hinge(3)-attach_world(3),0), horiz);
    alpha = min(max(alpha,0), pi/2);
    horiz_dir = [cos(phi), sin(phi), 0];
    vert_dir  = [0,0,1];
    anchor = hinge + (d_offset + r_pulley*sin(alpha))*horiz_dir + r_pulley*cos(alpha)*vert_dir;
end

function A = compute_structure_matrix(hinges, attach, r, R, cg, d_offset, r_pulley)
    n = size(hinges,1);
    A = zeros(6,n);
    for i = 1:n
        battach_cg = attach(i,:)' - cg;
        r_world    = R*battach_cg;
        b_world    = r + R*attach(i,:)';
        anchor_i   = compute_dynamic_anchor(hinges(i,:), b_world', d_offset, r_pulley)';
        l = anchor_i - b_world;
        u = l/norm(l);
        A(1:3,i) = u;
        A(4:6,i) = cross(r_world, u);
    end
end

function A = perturbed_structure(robot, zeta, r, R)
    % structure matrix of a perturbed robot, zeta = [hinge shifts (24); attachment shifts (24); CG shift (3)]
    hinges = robot.hinges + reshape(zeta(1:24), 3, 8)';
    attach = robot.attach + reshape(zeta(25:48), 3, 8)';
    cg     = robot.cg0 + zeta(49:51);
    A = compute_structure_matrix(hinges, attach, r, R, cg, robot.d, robot.rp);
end

function [r, R, w] = random_pose(mc)
    r = (mc.pos_lo + (mc.pos_hi - mc.pos_lo).*rand(1,3))';
    eul = (mc.eul_max.*(2*rand(1,3) - 1))';
    w = (mc.w_center + mc.w_dev.*(2*rand(1,6) - 1))';
    R = compute_rotation_matrix(eul)';
end


%% ---- interval boxes ---- %%

function [A_lo, A_hi] = entry_range_L2(Hp, Pp, r, R, cg0, d, rp, zeta_h, zeta_a, zeta_c)
    % range of every a_ij when each hinge lies in a ball of radius zeta_h, each attachment point in a
    % ball of radius zeta_a and the CG in a ball of radius zeta_c
    % NOTE: uncertainty in moment arm and cable direction are decoupled here (conservative)
    n  = size(Hp,1);
    A_lo = zeros(6,n);
    A_hi = zeros(6,n);
    zl = zeta_h + zeta_a;                     % largest change of the cable vector
    zr = zeta_a + zeta_c;                     % largest change of the moment arm
    E  = eye(3);
    for i = 1:n
        bw = r + R*Pp(i,:)';                                   % attachment point in world frame
        l0 = compute_dynamic_anchor(Hp(i,:), bw', d, rp)' - bw;
        L0 = norm(l0);
        u0 = l0/L0;
        theta = asin(min(zl/L0, 1));                           % largest angle between u and u0
        r0 = R*(Pp(i,:)' - cg0);                               % nominal moment arm
        for k = 1:3
            [lo, hi] = cap_range(u0, E(:,k), theta);
            A_lo(k,i) = lo;
            A_hi(k,i) = hi;
            [lo, hi] = cap_range(u0, cross(E(:,k), r0), theta);
            A_lo(3+k,i) = lo - zr;
            A_hi(3+k,i) = hi + zr;
        end
    end
end

function [lo, hi] = cap_range(u0, v, theta)
    % min / max of v'u over all unit vectors u within angle theta of u0
    nv = norm(v);
    if nv < 1e-12
        lo = 0; hi = 0;
        return
    end
    psi = acos(max(-1, min(1, u0'*v/nv)));                     % angle between u0 and v
    hi  = nv*cos(max(psi - theta, 0));
    lo  = nv*cos(min(psi + theta, pi));
end

function ranges = pulley_ranges(robot, mc, n_sweep, pad_deg)
    % swivel angle phi and elevation alpha of every pulley over the design space
    % (random poses plus the 64 corners of the position / orientation box)
    [cx, cy, cz, ex, ey, ez] = ndgrid([0 1], [0 1], [0 1], [-1 1], [-1 1], [-1 1]);
    corners = [cx(:), cy(:), cz(:), ex(:), ey(:), ez(:)];
    n_total = 64 + n_sweep;
    phi   = zeros(8, n_total);
    alpha = zeros(8, n_total);
    for k = 1:n_total
        if k <= 64
            r   = (mc.pos_lo + (mc.pos_hi - mc.pos_lo).*corners(k,1:3))';
            eul = (mc.eul_max.*corners(k,4:6))';
        else
            r   = (mc.pos_lo + (mc.pos_hi - mc.pos_lo).*rand(1,3))';
            eul = (mc.eul_max.*(2*rand(1,3) - 1))';
        end
        R = compute_rotation_matrix(eul)';
        for i = 1:8
            delta = r + R*robot.attach(i,:)' - robot.hinges(i,:)';
            phi(i,k)   = atan2(delta(2), delta(1));
            alpha(i,k) = min(max(atan2(max(-delta(3), 0), hypot(delta(1), delta(2))), 0), pi/2);
        end
    end
    pad = deg2rad(pad_deg);
    ranges.phi_c    = atan2(mean(sin(phi), 2), mean(cos(phi), 2));          % center azimuth of every pulley
    dphi            = atan2(sin(phi - ranges.phi_c), cos(phi - ranges.phi_c));
    ranges.dphi_lo  = min(dphi, [], 2) - pad;
    ranges.dphi_hi  = max(dphi, [], 2) + pad;
    ranges.alpha_lo = max(min(alpha, [], 2) - pad, 0);
    ranges.alpha_hi = min(max(alpha, [], 2) + pad, pi/2);
    offset = sqrt((robot.d + robot.rp*sin(alpha)).^2 + (robot.rp*cos(alpha)).^2);   % hinge to exit point
    ranges.offset_lo = min(offset, [], 2);
    ranges.offset_hi = max(offset, [], 2);
    ranges.travel = (robot.d + robot.rp*sin(ranges.alpha_hi)).*(ranges.dphi_hi - ranges.dphi_lo);
end

function [A_lo, A_hi] = entry_range_pulley(robot, r, R, ranges)
    % range of every a_ij over all exit points allowed by the swivel and elevation ranges
    % (21 x 5 grid over the exit-point locus, attachment points and CG nominal)
    A_lo =  inf(6,8);
    A_hi = -inf(6,8);
    for i = 1:8
        b_world = r + R*robot.attach(i,:)';
        arm     = R*(robot.attach(i,:)' - robot.cg0);
        for phi = ranges.phi_c(i) + linspace(ranges.dphi_lo(i), ranges.dphi_hi(i), 21)
            for alpha = linspace(ranges.alpha_lo(i), ranges.alpha_hi(i), 5)
                anchor = robot.hinges(i,:)' + (robot.d + robot.rp*sin(alpha))*[cos(phi); sin(phi); 0] ...
                         + robot.rp*cos(alpha)*[0; 0; 1];
                u   = (anchor - b_world)/norm(anchor - b_world);
                col = [u; cross(arm, u)];
                A_lo(:,i) = min(A_lo(:,i), col);
                A_hi(:,i) = max(A_hi(:,i), col);
            end
        end
    end
    pad  = 0.02*(A_hi - A_lo) + 1e-5;     % covers the gaps between grid points
    A_lo = A_lo - pad;
    A_hi = A_hi + pad;
end


%% ---- LPs ---- %%

function T = tension_lp(A_extra, b_extra, f_extra, A_eq, b_eq, lp)
    % LP shared by both methods
    k = numel(f_extra);
    I = eye(8);
    f = [lp.c_T*ones(8,1); f_extra; -lp.c_s; lp.c_u*ones(8,1)];
    A_ineq = [A_extra, zeros(size(A_extra,1), 9);
              -I, zeros(8,k), ones(8,1),  zeros(8);     % T_min + s <= T
               I, zeros(8,k), ones(8,1),  zeros(8);     % T <= T_max - s
              -I, zeros(8,k), zeros(8,1), -I];          % T_ref - T <= u
    b_ineq = [b_extra; -lp.T_min; lp.T_max; -lp.T_ref];
    if ~isempty(A_eq)
        A_eq = [A_eq, zeros(6, k+9)];
    end
    lb = [lp.T_min; zeros(k,1); 0; zeros(8,1)];
    ub = [lp.T_max; inf(k,1); min(lp.T_max - lp.T_min)/2; inf(8,1)];

    [x, ~, flag] = linprog(f, A_ineq, b_ineq, A_eq, b_eq, lb, ub, lp.options);
    if flag ~= 1
        T = nan(8,1);                               % infeasible, reported as missing
        return
    end
    T = min(max(x(1:8), lp.T_min), lp.T_max);       % remove solver round-off
end

function T = nominal_lp(A, w, lp)
    % exact equilibrium on the model:  A*T = w
    T = tension_lp(zeros(0,8), zeros(0,1), zeros(0,1), A, w, lp);
end

function T = robust_lp(A_lo, A_hi, w, c, lp)
    % worst case residual over the box:  z >= A_hi*T - w,  z >= w - A_lo*T,  objective + c*w_z'*z
    T = tension_lp([A_hi, -eye(6); -A_lo, -eye(6)], [w; -w], c*lp.w_z, [], [], lp);
end

function margin = tension_margin(A, w, lp)
    % largest s such that A*T = w with T_min + s <= T <= T_max - s
    % margin < 0 : no tensions within the limits can balance w
    I = eye(8);
    [x, ~, flag] = linprog([zeros(8,1); -1], [-I, ones(8,1); I, ones(8,1)], [-lp.T_min; lp.T_max], ...
                           [A, zeros(6,1)], w, [zeros(8,1); -1e3], [inf(8,1); 1e3], lp.options);
    if flag == 1
        margin = x(end);
    else
        margin = -inf;
    end
end


%% ---- evaluation on the true robot ---- %%

function zeta = random_zeta(radius)
    % random geometry: every point moved by its full ball radius in a random direction
    v = randn(3, numel(radius));
    v = v./vecnorm(v);
    zeta = reshape(v.*radius', [], 1);
end

function [res_F, res_M, res_axis] = worst_residual(T, A_rand, w)
    % worst residual wrench of the tensions T over the random true geometries in A_rand
    E = zeros(6, numel(A_rand));                               % residual of every true geometry
    for j = 1:numel(A_rand)
        E(:,j) = A_rand{j}*T - w;
    end
    res_F    = max(vecnorm(E(1:3,:)));
    res_M    = max(vecnorm(E(4:6,:)));
    res_axis = max(abs(E), [], 2);
end


%% ---- studies ---- %%

function s1 = study_tolerances(robot, lp, mc, radius0, scales, c_list)
    % designs: 1 = nominal LP, 1+k = robust LP with c = c_list(k)
    n_d = 1 + numel(c_list);  n_s = numel(scales);  n_p = mc.n_poses;
    s1.res_F = nan(n_d, n_s, n_p);  s1.res_M = s1.res_F;  s1.sum_T = s1.res_F;  s1.min_T = s1.res_F;
    s1.time  = s1.res_F;
    s1.res_axis = nan(6, n_d, n_s, n_p);
    s1.T = nan(8, n_d, n_s, n_p);
    s1.n_rejected = 0;

    clock = tic;
    k = 0;
    while k < n_p
        [r, R, w] = random_pose(mc);
        A_nom = compute_structure_matrix(robot.hinges, robot.attach, r, R, robot.cg0, robot.d, robot.rp);
        if tension_margin(A_nom, w, lp) < 0      % skip wrenches the cables cannot balance
            s1.n_rejected = s1.n_rejected + 1;
            continue
        end
        k = k + 1;
        tic; T_nom = nominal_lp(A_nom, w, lp); t_nom = toc;

        for q = 1:n_s
            radius = scales(q)*radius0;
            [A_lo, A_hi] = entry_range_L2(robot.hinges, robot.attach, r, R, robot.cg0, robot.d, robot.rp, ...
                                          radius(1), radius(9), radius(17));

            A_rand = cell(1, mc.n_geom);                       % same true geometries for every design
            for j = 1:mc.n_geom
                A_rand{j} = perturbed_structure(robot, random_zeta(radius), r, R);
            end

            for d = 1:n_d
                if d == 1
                    T = T_nom;  t = t_nom;
                else
                    tic; T = robust_lp(A_lo, A_hi, w, c_list(d-1), lp); t = toc;
                end
                s1.time(d,q,k) = t;
                if any(isnan(T)), continue, end
                [s1.res_F(d,q,k), s1.res_M(d,q,k), s1.res_axis(:,d,q,k)] = ...
                    worst_residual(T, A_rand, w);
                s1.sum_T(d,q,k) = sum(T);
                s1.min_T(d,q,k) = min(T);
                s1.T(:,d,q,k)   = T;
            end
        end
        if mod(k, 10) == 0
            fprintf('study 1: pose %3d of %d   (%4.0f s)\n', k, n_p, toc(clock))
        end
    end
end

function s2 = study_no_pulley(robot, lp, mc, ranges, c_list, c_main)
    % designs, all except the last use the model WITHOUT pulleys:
    %   1         nominal LP
    %   1+k       robust LP on the swivel box, c = c_list(k)
    %   n_c+2     robust LP on the ball box (pulley-agnostic control), c = c_main
    %   n_c+3     nominal LP on the center of the swivel box (control, same information without the min-max)
    %   n_c+4     nominal LP with the pulley model (reference)
    n_c = numel(c_list);  n_d = n_c + 4;  n_p = mc.n_poses;
    s2.res_F = nan(n_d, n_p);  s2.res_M = s2.res_F;  s2.sum_T = s2.res_F;  s2.min_T = s2.res_F;
    s2.res_axis = nan(6, n_d, n_p);
    s2.T = nan(8, n_d, n_p);
    s2.in_box = false(1, n_p);
    s2.n_rejected = 0;
    r_ball = max(ranges.offset_hi);      % ball radius = largest hinge-to-exit distance

    clock = tic;
    k = 0;
    while k < n_p
        [r, R, w] = random_pose(mc);
        A_nom = compute_structure_matrix(robot.hinges, robot.attach, r, R, robot.cg0, 0, 0);   % no pulleys
        if tension_margin(A_nom, w, lp) < 0
            s2.n_rejected = s2.n_rejected + 1;
            continue
        end
        k = k + 1;
        A_true = compute_structure_matrix(robot.hinges, robot.attach, r, R, robot.cg0, robot.d, robot.rp);
        [A_lo, A_hi] = entry_range_pulley(robot, r, R, ranges);                                   % swivel box
        [B_lo, B_hi] = entry_range_L2(robot.hinges, robot.attach, r, R, robot.cg0, 0, 0, r_ball, 0, 0); % ball box
        A_box_center = (A_lo + A_hi)/2;

        s2.in_box(k) = all(A_true(:) >= A_lo(:)) && all(A_true(:) <= A_hi(:));

        T_all = zeros(8, n_d);
        T_all(:,1) = nominal_lp(A_nom, w, lp);
        for j = 1:n_c
            T_all(:,1+j) = robust_lp(A_lo, A_hi, w, c_list(j), lp);
        end
        T_all(:,n_c+2) = robust_lp(B_lo, B_hi, w, c_main, lp);
        T_all(:,n_c+3) = nominal_lp(A_box_center, w, lp);
        T_all(:,n_c+4) = nominal_lp(A_true, w, lp);

        for d = 1:n_d
            T = T_all(:,d);
            if any(isnan(T)), continue, end
            e = A_true*T - w;                                   % residual on the true robot
            s2.res_F(d,k) = norm(e(1:3));
            s2.res_M(d,k) = norm(e(4:6));
            s2.res_axis(:,d,k) = abs(e);
            s2.sum_T(d,k) = sum(T);
            s2.min_T(d,k) = min(T);
            s2.T(:,d,k)   = T;
        end
        if mod(k, 10) == 0
            fprintf('study 2: pose %3d of %d   (%4.0f s)\n', k, n_p, toc(clock))
        end
    end
end


%% ---- statistics ---- %%

function m = med(x)
    % median ignoring missing values
    m = median(x(~isnan(x)));
end

%% ---- printed results ---- %%

function J = true_objective(sum_T, res_axis, lp, c)
    % robust LP objective on the true robot: c_T*sum(T) + c*w_z'*|worst residual per axis|
    J = lp.c_T*sum_T(:)' + c*lp.w_z'*reshape(res_axis, 6, []);
end

function print_summary(s1, s2, ranges, scales, c_list, c_main)
    % the most important results (medians over the poses)
    i_main = 1 + find(c_list == c_main);
    fprintf('\n===== STUDY 1: geometric tolerances (nominal LP vs robust LP, c = %g) =====\n', c_main)
    fprintf('   s | worst |r_F| [N]   | worst |r_M| [Nm]  | min T [N]\n')
    fprintf('     |  nominal  robust  |  nominal  robust  |  nominal  robust\n')
    for q = 1:numel(scales)
        fprintf('  %2g | %7.2f %7.2f   | %7.2f %7.2f   | %7.1f %7.1f\n', scales(q), ...
                med(s1.res_F(1,q,:)), med(s1.res_F(i_main,q,:)), med(s1.res_M(1,q,:)), med(s1.res_M(i_main,q,:)), ...
                med(s1.min_T(1,q,:)), med(s1.min_T(i_main,q,:)))
    end

    n_c = numel(c_list);
    designs = [1, i_main, n_c+2, n_c+3, n_c+4];
    names = {'Nominal LP', 'Robust LP (swivel set)', 'Robust LP (ball set)', 'Nominal LP (box center)', ...
             'Reference (pulley model)'};
    fprintf('\n===== STUDY 2: LPs without a pulley model, true robot with pulleys =====\n')
    fprintf('  pulley | swivel [deg]     | elevation [deg] | exit offset [cm] | exit-point travel [cm]\n')
    for i = 1:8
        fprintf('  %6d | %6.1f to %5.1f | %4.1f to %4.1f    | %4.2f to %4.2f     | %4.2f\n', i, rad2deg(ranges.dphi_lo(i)), ...
                rad2deg(ranges.dphi_hi(i)), rad2deg(ranges.alpha_lo(i)), rad2deg(ranges.alpha_hi(i)), ...
                100*ranges.offset_lo(i), 100*ranges.offset_hi(i), 100*ranges.travel(i))
    end
    fprintf('\n')
    fprintf('  design                   | |r_F| [N] | |r_M| [Nm] | min T [N] | infeasible poses\n')
    for j = 1:5
        fprintf('  %-24s | %8.2f  | %9.3f  | %8.1f  | %d\n', names{j}, med(s2.res_F(designs(j),:)), ...
                med(s2.res_M(designs(j),:)), med(s2.min_T(designs(j),:)), sum(isnan(s2.res_F(designs(j),:))))
    end
    fprintf('  robust LP reduces the median |r_F| by %.0f %%\n\n', 100*(1 - med(s2.res_F(i_main,:))/med(s2.res_F(1,:))))
end

function print_paper_numbers(s1, s2, lp, scales, c_list, c_main, c_alt)
    % the other numbers quoted in the paper (all medians over the poses unless stated)
    i_main = 1 + find(c_list == c_main);
    i_alt  = 1 + find(c_list == c_alt);
    n_s = numel(scales);

    fprintf('===== STUDY 1: more numbers (%d poses rejected) =====\n', s1.n_rejected)
    fprintf('   s | dF rob-nom | dM rob-nom | sum T nom  rob | J nom  rob | J rob lower | F rob higher | M rob lower | Fz nom  rob\n')
    for q = 1:n_s
        F_nom = squeeze(s1.res_F(1,q,:));  F_rob = squeeze(s1.res_F(i_main,q,:));
        M_nom = squeeze(s1.res_M(1,q,:));  M_rob = squeeze(s1.res_M(i_main,q,:));
        J_nom = true_objective(s1.sum_T(1,q,:), s1.res_axis(:,1,q,:), lp, c_main);
        J_rob = true_objective(s1.sum_T(i_main,q,:), s1.res_axis(:,i_main,q,:), lp, c_main);
        fprintf('  %2g | %10.2f | %10.2f | %6.1f %6.1f | %5.0f %5.0f | %9.0f %% | %10.0f %% | %9.0f %% | %5.2f %5.2f\n', ...
                scales(q), med(F_rob - F_nom), med(M_rob - M_nom), med(s1.sum_T(1,q,:)), med(s1.sum_T(i_main,q,:)), ...
                med(J_nom), med(J_rob), 100*mean(J_rob < J_nom), 100*mean(F_rob > F_nom), 100*mean(M_rob < M_nom), ...
                med(s1.res_axis(3,1,q,:)), med(s1.res_axis(3,i_main,q,:)))
    end

    fprintf('\nrobust LP with c = %g:\n', c_alt)
    fprintf('   s | |r_F| | |r_M| | sum T | min T | J lower than nominal\n')
    for q = 1:n_s
        J_nom = true_objective(s1.sum_T(1,q,:), s1.res_axis(:,1,q,:), lp, c_main);
        J_alt = true_objective(s1.sum_T(i_alt,q,:), s1.res_axis(:,i_alt,q,:), lp, c_main);
        fprintf('  %2g | %5.2f | %5.2f | %5.1f | %5.1f | %3.0f %%\n', scales(q), med(s1.res_F(i_alt,q,:)), ...
                med(s1.res_M(i_alt,q,:)), med(s1.sum_T(i_alt,q,:)), med(s1.min_T(i_alt,q,:)), 100*mean(J_alt < J_nom))
    end

    fprintf('\n  LP solve time: nominal %.1f ms, robust %.1f ms\n', 1000*med(s1.time(1,:,:)), 1000*med(s1.time(2:end,:,:)))

    n_c = numel(c_list);
    designs = [1, i_main, n_c+2, n_c+3, n_c+4];
    names = {'Nominal LP', 'Robust LP (swivel set)', 'Robust LP (ball set)', 'Nominal LP (box center)', ...
             'Reference (pulley model)'};
    fprintf('\n===== STUDY 2: more numbers (%d poses rejected, true A inside the swivel box at %.0f %% of the poses) =====\n', ...
            s2.n_rejected, 100*mean(s2.in_box))
    fprintf('  design                   | sum T | d|r_F| vs nominal | worst |r_F| | 90th percentile |r_F|\n')
    for j = 1:5
        F = s2.res_F(designs(j),:);
        F_sorted = sort(F(~isnan(F)));
        fprintf('  %-24s | %5.1f | %8.2f          | %6.2f      | %6.2f\n', names{j}, med(s2.sum_T(designs(j),:)), ...
                med(F - s2.res_F(1,:)), F_sorted(end), F_sorted(round(0.9*numel(F_sorted))))
    end
    F_nom = s2.res_F(1,:);  F_rob = s2.res_F(i_main,:);  F_ball = s2.res_F(n_c+2,:);  F_mid = s2.res_F(n_c+3,:);
    both = ~isnan(F_rob) & ~isnan(F_mid);
    fprintf('  robust - box center: median %.3f N, robust better (> 1 mN) at %.0f %%, box center better at %.0f %%\n', ...
            med(F_rob(both) - F_mid(both)), 100*mean(F_rob(both) < F_mid(both) - 1e-3), 100*mean(F_mid(both) < F_rob(both) - 1e-3))
    fprintf('  ball set better than nominal (> 1 mN) at %.0f %% of the poses\n', 100*mean(F_ball < F_nom - 1e-3))
    fprintf('  where the box-center LP is infeasible: robust |r_F| = %.2f N, nominal |r_F| = %.2f N\n', ...
            max(F_rob(isnan(F_mid))), max(F_nom(isnan(F_mid))))
    fprintf('  |r_Fz| nominal %.2f N, robust %.3f N; |r_Fy| nominal %.3f N, robust %.3f N\n\n', ...
            med(s2.res_axis(3,1,:)), med(s2.res_axis(3,i_main,:)), med(s2.res_axis(2,1,:)), med(s2.res_axis(2,i_main,:)))
end


%% ---- plots ---- %%

function ax = new_plot(width, height)
    % one plot in its own hidden figure, width and height in inches
    % (5 x 4 for half the page width in the paper, 10 x 4 for the full page width)
    fig = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 width height], 'Color', 'w');
    ax = axes(fig);
    hold(ax, 'on');
    grid(ax, 'on');
    box(ax, 'on');
    set(ax, 'LineWidth', 1);
end

function save_plot(ax, name)
    % give every text in the figure the same font size, save it in the figures folder and close it
    fig = ancestor(ax, 'figure');
    set(findall(fig, '-property', 'FontSize'), 'FontSize', 16);
    exportgraphics(fig, fullfile('figures', [name '.png']), 'Resolution', 300);
    close(fig);
    fprintf('saved figures/%s.png\n', name)
end

function c = colors(name)
    switch name
        case 'nominal', c = [0.15 0.49 0.88];
        case 'robust',  c = [0.00 0.54 0.09];
        case 'ball',    c = [0.96 0.45 0.19];
        case 'center',  c = [0.42 0.30 0.89];
    end
end

function swarm(ax, x, y, color, width)
    % bee swarm of y at position x with a black median bar
    y = y(:);
    y = y(~isnan(y));
    swarmchart(ax, x*ones(size(y)), y, 10, color, 'filled', 'XJitterWidth', width);
    plot(ax, x + 0.55*width*[-1 1], median(y)*[1 1], 'k-', 'LineWidth', 2);
end

function h = median_line(ax, x, Y, color)
    % median over the poses (columns of Y) at every x
    m = zeros(size(x));
    for i = 1:numel(x)
        m(i) = med(Y(i,:));
    end
    h = plot(ax, x, m, 'o-', 'Color', color, 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', color);
end

function axis_swarm(ax, res_axis, colors_used, offsets, width)
    % worst residual per wrench axis, res_axis is (6 x designs x poses)
    for k = 1:6
        for i = 1:size(res_axis, 2)
            swarm(ax, k + offsets(i), res_axis(k,i,:), colors_used(i,:), width);
        end
    end
    set(ax, 'XTick', 1:6, 'XTickLabel', {'F_x', 'F_y', 'F_z', 'M_x', 'M_y', 'M_z'});
    xlim(ax, [0.5 6.5]);
end

function legend_top(ax, h, labels, n_columns)
    legend(ax, h, labels, 'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', n_columns);
end

function plot_robot(robot, mc)
    % robot at the center of the workspace with zero orientation, 3-D view and top view,
    % with the axes of the robot frame and the payload frame
    r = ((mc.pos_lo + mc.pos_hi)/2)';
    lo = min(robot.attach);  hi = max(robot.attach);
    payload = [lo(1) lo(2) lo(3); hi(1) lo(2) lo(3); hi(1) hi(2) lo(3); lo(1) hi(2) lo(3);
               lo(1) lo(2) hi(3); hi(1) lo(2) hi(3); hi(1) hi(2) hi(3); lo(1) hi(2) hi(3)] + r';
    workspace = [mc.pos_lo; mc.pos_hi(1) mc.pos_lo(2:3); mc.pos_hi(1:2) mc.pos_lo(3); mc.pos_lo(1) mc.pos_hi(2) mc.pos_lo(3)];
    workspace = [workspace; workspace + [0 0 mc.pos_hi(3) - mc.pos_lo(3)]];
    edges = [1 2; 2 3; 3 4; 4 1; 5 6; 6 7; 7 8; 8 5; 1 5; 2 6; 3 7; 4 8];
    files = {'fig_robot_geometry_3d', 'fig_robot_geometry_top'};
    for v = 1:2
        ax = new_plot(5 + (v == 1), 4);
        for i = 1:8
            b = r + robot.attach(i,:)';
            a = compute_dynamic_anchor(robot.hinges(i,:), b', robot.d, robot.rp)';
            plot3(ax, [a(1) b(1)], [a(2) b(2)], [a(3) b(3)], '-', 'Color', colors('nominal'), 'LineWidth', 1.5);
            plot3(ax, b(1), b(2), b(3), 'ko', 'MarkerFaceColor', colors('robust'), 'MarkerSize', 6);
        end
        plot3(ax, robot.hinges(:,1), robot.hinges(:,2), robot.hinges(:,3), 'ks', 'MarkerFaceColor', 'k', 'MarkerSize', 7);
        draw_frame(ax, [0 0 0]', 2, '0', v == 1);           % robot (world) frame
        if v == 1                                           % in the top view the payload origin lies on the robot origin
            draw_frame(ax, r, 2, 'P', true);                % payload frame, origin at the bottom-face center
        end
        for pair = [1 2; 3 4; 5 6; 7 8]'                          % one label per pair of hinges
            c = mean(robot.hinges(pair,:));
            text(ax, c(1) + 0.9*sign(c(1)), c(2) + 0.9*sign(c(2)), c(3) + 0.5 + 0.6*(v == 1), ...
                 sprintf('%d,%d', pair), 'HorizontalAlignment', 'center');
        end
        for e = 1:12
            plot3(ax, payload(edges(e,:),1), payload(edges(e,:),2), payload(edges(e,:),3), 'k-', 'LineWidth', 1.5);
            plot3(ax, workspace(edges(e,:),1), workspace(edges(e,:),2), workspace(edges(e,:),3), '-', ...
                  'Color', [0.5 0.5 0.5], 'LineWidth', 1.2);
        end
        xlim(ax, [-9.5 9.5]);  ylim(ax, [-7 7]);  zlim(ax, [0 6.5]);
        daspect(ax, [1 1 1]);
        xlabel(ax, 'x [m]');  ylabel(ax, 'y [m]');
        if v == 1
            zlabel(ax, 'z [m]');  view(ax, -30, 28);  set(ax, 'ZTick', 0:3:6);
        else
            view(ax, 2);
        end
        save_plot(ax, files{v});
    end
end

function draw_frame(ax, origin, len, name, show_z)
    % coordinate axes of one frame as arrows (x red, y green, z blue) with labels x_name, y_name, z_name
    % the z axis is left out of the top view because it points at the reader
    axis_colors = [0.85 0 0; 0 0.6 0; 0 0 0.85];
    letters = 'xyz';
    n_axes = 2 + show_z;
    for k = 1:n_axes
        d = zeros(3,1);  d(k) = len;
        quiver3(ax, origin(1), origin(2), origin(3), d(1), d(2), d(3), 0, ...
                'Color', axis_colors(k,:), 'LineWidth', 2, 'MaxHeadSize', 0.5);
        p = origin + 1.25*d;
        text(ax, p(1), p(2), p(3), [letters(k) '_' name], 'HorizontalAlignment', 'center');
    end
end

function plot_study1(s1, lp, scales, c_list, c_main, c_alt)
    i_main = 1 + find(c_list == c_main);
    n_s = numel(scales);
    two_colors = [colors('nominal'); colors('robust')];
    labels = {'Nominal LP', sprintf('Robust LP (c = %g)', c_main)};

    % medians versus the uncertainty scale
    J = zeros(2, n_s, size(s1.res_F, 3));
    for q = 1:n_s
        J(1,q,:) = true_objective(s1.sum_T(1,q,:), s1.res_axis(:,1,q,:), lp, c_main);
        J(2,q,:) = true_objective(s1.sum_T(i_main,q,:), s1.res_axis(:,i_main,q,:), lp, c_main);
    end
    data   = {s1.res_F([1 i_main],:,:), s1.res_M([1 i_main],:,:), s1.sum_T([1 i_main],:,:), s1.min_T([1 i_main],:,:), J};
    ylabels = {'worst |r_F| [N]', 'worst |r_M| [Nm]', '\Sigma T [N]', 'min_i T_i [N]', sprintf('J (c = %g)', c_main)};
    files  = {'fig_s1_resF_vs_scale', 'fig_s1_resM_vs_scale', 'fig_s1_sumT_vs_scale', 'fig_s1_minT_vs_scale', 'fig_s1_J_vs_scale'};
    for p = 1:5
        ax = new_plot(5, 4);
        h = zeros(1,2);
        for i = 1:2
            h(i) = median_line(ax, scales, squeeze(data{p}(i,:,:)), two_colors(i,:));
        end
        if p == 4, plot(ax, scales, lp.T_min(1)*ones(size(scales)), 'k--', 'LineWidth', 1.2); end
        xlabel(ax, 'uncertainty scale s');  ylabel(ax, ylabels{p});  xlim(ax, scales([1 end]));
        legend_top(ax, h, labels, 2);
        save_plot(ax, files{p});
    end

    % worst residual per axis and commanded tensions at the stated and the largest uncertainty
    for q = [1 n_s]
        ax = new_plot(10, 4);
        axis_swarm(ax, s1.res_axis(:,[1 i_main],q,:), two_colors, [-0.2 0.2], 0.3);
        h = [plot(ax, nan, nan, 'o', 'Color', two_colors(1,:), 'MarkerFaceColor', two_colors(1,:), 'MarkerSize', 7), ...
             plot(ax, nan, nan, 'o', 'Color', two_colors(2,:), 'MarkerFaceColor', two_colors(2,:), 'MarkerSize', 7)];
        ylabel(ax, 'worst |r_k| [N, Nm]');
        legend_top(ax, h, labels, 2);
        save_plot(ax, sprintf('fig_s1_axes_scale%g', scales(q)));

        ax = new_plot(5, 4);
        swarm(ax, 1, s1.T(:,1,q,:), two_colors(1,:), 0.5);
        swarm(ax, 2, s1.T(:,i_main,q,:), two_colors(2,:), 0.5);
        plot(ax, [0.5 2.5], lp.T_min(1)*[1 1], 'k--', 'LineWidth', 1.2);
        set(ax, 'XTick', 1:2, 'XTickLabel', {'Nominal LP', 'Robust LP'});  xlim(ax, [0.5 2.5]);
        ylabel(ax, 'commanded T_i [N]');
        save_plot(ax, sprintf('fig_s1_tensions_scale%g', scales(q)));
    end

    % residual weight sweep, one line per uncertainty scale (light to dark blue)
    data    = {s1.res_F, s1.res_M, s1.sum_T, s1.min_T};
    ylabels = {'median worst |r_F| [N]', 'median worst |r_M| [Nm]', 'median \Sigma T [N]', 'median min_i T_i [N]'};
    files   = {'fig_s1_csweep_resF', 'fig_s1_csweep_resM', 'fig_s1_csweep_sumT', 'fig_s1_csweep_minT'};
    for p = 1:4
        ax = new_plot(5, 4);
        h = zeros(1, n_s);
        for q = 1:n_s
            shade = 0.35 + 0.65*(q-1)/(n_s-1);
            color = 1 - shade*[0.90 0.65 0.25];
            m = zeros(size(c_list));
            for j = 1:numel(c_list)
                m(j) = med(data{p}(1+j,q,:));
            end
            h(q) = plot(ax, c_list, m, 'o-', 'Color', color, 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', color);
        end
        set(ax, 'XScale', 'log');
        xline(ax, c_main, 'k:', 'LineWidth', 1.2);
        xline(ax, c_alt, 'k-.', 'LineWidth', 1.2);
        xlabel(ax, 'residual weight c');  ylabel(ax, ylabels{p});
        legend_top(ax, h, arrayfun(@(s) sprintf('s = %g', s), scales, 'UniformOutput', false), 3);
        save_plot(ax, files{p});
    end
end

function plot_study2(s2, c_list, c_main)
    n_c = numel(c_list);
    designs = [1, 1 + find(c_list == c_main), n_c+2, n_c+3];
    four_colors = [colors('nominal'); colors('robust'); colors('ball'); colors('center')];
    labels = {'Nominal LP', 'Robust LP', 'Robust LP (ball)', 'Nominal LP (box center)'};
    short  = {'Nominal', 'Robust', 'Ball', 'Center'};

    % residual on the true robot and commanded tensions (log axes, values below 1e-3 drawn at 1e-3)
    data    = {s2.res_F, s2.res_M};
    ylabels = {'|r_F| [N] (log scale)', '|r_M| [Nm] (log scale)'};
    files   = {'fig_pul_resF', 'fig_pul_resM'};
    for p = 1:2
        ax = new_plot(5, 4);
        for i = 1:4
            y = data{p}(designs(i),:);
            y(y < 1e-3) = 1e-3;                                % log axis, missing values stay missing
            swarm(ax, i, y, four_colors(i,:), 0.5);
        end
        set(ax, 'XTick', 1:4, 'XTickLabel', short, 'YScale', 'log');  xlim(ax, [0.5 4.5]);
        ylabel(ax, ylabels{p});
        save_plot(ax, files{p});
    end

    ax = new_plot(10, 4);
    y = s2.res_axis(:,designs,:);
    y(y < 1e-3) = 1e-3;
    axis_swarm(ax, y, four_colors, [-0.3 -0.1 0.1 0.3], 0.15);
    h = zeros(1,4);
    for i = 1:4
        h(i) = plot(ax, nan, nan, 'o', 'Color', four_colors(i,:), 'MarkerFaceColor', four_colors(i,:), 'MarkerSize', 7);
    end
    set(ax, 'YScale', 'log');
    ylabel(ax, '|r_k| [N, Nm] (log scale)');
    legend_top(ax, h, labels, 2);
    save_plot(ax, 'fig_pul_axes');

    ax = new_plot(5, 4);
    for i = 1:4
        swarm(ax, i, s2.T(:,designs(i),:), four_colors(i,:), 0.5);
    end
    plot(ax, [0.5 4.5], [10 10], 'k--', 'LineWidth', 1.2);
    set(ax, 'XTick', 1:4, 'XTickLabel', short);  xlim(ax, [0.5 4.5]);
    ylabel(ax, 'commanded T_i [N]');
    save_plot(ax, 'fig_pul_tensions');

    % residual weight sweep of the robust LP, the other designs as horizontal lines
    data    = {s2.res_F, s2.min_T};
    ylabels = {'median |r_F| [N] (log)', 'median min_i T_i [N]'};
    files   = {'fig_pul_csweep_resF', 'fig_pul_csweep_minT'};
    styles  = {'--', '-.', ':'};
    for p = 1:2
        ax = new_plot(5, 4);
        m = zeros(size(c_list));
        for j = 1:n_c
            m(j) = med(data{p}(1+j,:));
        end
        h = plot(ax, c_list, m, 'o-', 'Color', colors('robust'), 'LineWidth', 2, 'MarkerSize', 6, ...
                 'MarkerFaceColor', colors('robust'));
        others = designs([1 3 4]);
        other_colors = four_colors([1 3 4],:);
        for j = 1:3
            h(end+1) = plot(ax, c_list, med(data{p}(others(j),:))*ones(size(c_list)), styles{j}, ...
                            'Color', other_colors(j,:), 'LineWidth', 2); %#ok<AGROW>
        end
        set(ax, 'XScale', 'log');
        if p == 1, set(ax, 'YScale', 'log'); end
        xlabel(ax, 'residual weight c');  ylabel(ax, ylabels{p});
        legend_top(ax, h, {'Robust', 'Nominal', 'Ball', 'Center'}, 4);
        save_plot(ax, files{p});
    end
end
