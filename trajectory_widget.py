import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from benchmark import run_benchmarks
from trajectory_simulator import (
    trajectory_sphere,
    trajectory_general,
    generate_random_profile,
)

# Set to True to automatically maximize the window on startup
AUTO_MAXIMIZE = True


def maximize_window(fig):
    """Maximize the Matplotlib figure window across common desktop backends."""
    try:
        manager = fig.canvas.manager
        backend = plt.get_backend().lower()
        if "tk" in backend:
            try:
                manager.window.state("zoomed")  # Windows
            except Exception:
                manager.window.attributes("-zoomed", True)  # Linux fallback
        elif "qt" in backend:
            manager.window.showMaximized()
        elif "wx" in backend:
            manager.frame.Maximize(True)
    except Exception:
        pass  # Gracefully fall back to default figsize if unsupported


def make_parabolic_profile(length):
    """Symmetric parabolic half-thickness profile over [0, length]."""
    half = length / 2.0
    return lambda x: 0.35 * length * (1.0 - ((x - half) / half) ** 2)


def launch_widget():
    # Unit-length random splines so changing the Length slider stretches
    # the shape smoothly without extrapolating outside [0, 1].
    state = {
        "unit_front": generate_random_profile(1.0),
        "unit_bottom": generate_random_profile(1.0),
    }

    fig = plt.figure(figsize=(12.5, 7.5))
    fig.canvas.manager.set_window_title("Projectile Trajectory Simulator Widget")

    if AUTO_MAXIMIZE:
        maximize_window(fig)

    # ==========================================
    # Plot Axes Layout
    # ==========================================
    ax_traj = fig.add_axes([0.07, 0.39, 0.48, 0.53])
    ax_vel = fig.add_axes([0.63, 0.66, 0.34, 0.26])
    ax_shape = fig.add_axes([0.63, 0.39, 0.34, 0.19])

    (line_traj_rk4,) = ax_traj.plot([], [], lw=2.2, color="#1f77b4", label="RK4")
    (line_traj_euler,) = ax_traj.plot([], [], lw=2.0, ls="--", color="#d62728", label="Euler")
    ax_traj.set_title("Projectile Trajectory")
    ax_traj.set_xlabel("Horizontal Distance (m)")
    ax_traj.set_ylabel("Height (m)")
    ax_traj.grid(True, alpha=0.4)

    stats_text = ax_traj.text(
        0.02, 0.97, "", transform=ax_traj.transAxes, va="top", ha="left",
        fontsize=9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    # Velocity lines for both RK4 (solid) and Euler (dashed)
    (line_vx_rk4,) = ax_vel.plot([], [], lw=1.9, color="#2ca02c", label="Vx (RK4)")
    (line_vy_rk4,) = ax_vel.plot([], [], lw=1.9, color="#ff7f0e", label="Vy (RK4)")
    (line_vx_euler,) = ax_vel.plot([], [], lw=1.8, ls="--", color="#17becf", label="Vx (Euler)")
    (line_vy_euler,) = ax_vel.plot([], [], lw=1.8, ls="--", color="#d62728", label="Vy (Euler)")
    ax_vel.set_title("Velocity vs Time")
    ax_vel.set_xlabel("Time (s)")
    ax_vel.set_ylabel("Velocity (m/s)")
    ax_vel.margins(x=0.03, y=0.18)
    ax_vel.grid(True, alpha=0.4)

    # ==========================================
    # Interactive Widget Controls (Bottom Area)
    # ==========================================
    ax_speed = fig.add_axes([0.13, 0.26, 0.32, 0.022])
    ax_angle = fig.add_axes([0.13, 0.215, 0.32, 0.022])
    ax_mass = fig.add_axes([0.13, 0.17, 0.32, 0.022])
    ax_size = fig.add_axes([0.13, 0.125, 0.32, 0.022])
    ax_step = fig.add_axes([0.13, 0.08, 0.32, 0.022])
    ax_points = fig.add_axes([0.13, 0.035, 0.32, 0.022])

    s_speed = Slider(ax_speed, "Launch Speed (m/s)", 5.0, 50.0, valinit=15.0, valstep=0.5)
    s_angle = Slider(ax_angle, "Launch Angle (deg)", 5.0, 85.0, valinit=45.0, valstep=1.0)
    s_mass = Slider(ax_mass, "Mass (kg)", 0.5, 20.0, valinit=3.0, valstep=0.5)
    s_size = Slider(ax_size, "Radius / Length (m)", 0.1, 3.0, valinit=0.5, valstep=0.05)
    s_step = Slider(ax_step, "Step Size h (s)", 0.005, 0.15, valinit=0.02, valstep=0.005)
    s_points = Slider(ax_points, "Profile Points", 3, 15, valinit=6, valstep=1)

    ax_radio_shape = fig.add_axes([0.50, 0.13, 0.18, 0.15])
    ax_radio_shape.set_title("Shape Model", fontsize=9.5)
    r_shape = RadioButtons(ax_radio_shape, ("Sphere", "General (Random)", "General (Parabolic)"))

    ax_radio_method = fig.add_axes([0.70, 0.13, 0.13, 0.15])
    ax_radio_method.set_title("Integrator", fontsize=9.5)
    r_method = RadioButtons(ax_radio_method, ("RK4", "Euler", "Compare Both"))

    ax_radio_view = fig.add_axes([0.85, 0.13, 0.13, 0.15])
    ax_radio_view.set_title("View Mode", fontsize=9.5)
    r_view = RadioButtons(ax_radio_view, ("Auto-Fit", "1:1 Scale", "Lock View"))

    ax_btn_random = fig.add_axes([0.50, 0.045, 0.15, 0.05])
    btn_random = Button(ax_btn_random, "New Random")

    ax_btn_reset = fig.add_axes([0.665, 0.045, 0.15, 0.05])
    btn_reset = Button(ax_btn_reset, "Reset")

    ax_btn_bench = fig.add_axes([0.83, 0.045, 0.15, 0.05])
    btn_bench = Button(ax_btn_bench, "Benchmark")

    # ==========================================
    # Update Callback
    # ==========================================
    def update(_=None):
        speed = s_speed.val
        angle_rad = math.radians(s_angle.val)
        vx0 = speed * math.cos(angle_rad)
        vy0 = speed * math.sin(angle_rad)
        mass = s_mass.val
        size = s_size.val
        h = s_step.val
        shape_mode = r_shape.value_selected
        method_mode = r_method.value_selected
        view_mode = r_view.value_selected

        front_prof = None
        bottom_prof = None
        if shape_mode == "General (Random)":
            uf, ub = state["unit_front"], state["unit_bottom"]
            front_prof = lambda x, _uf=uf, _L=size: float(_uf(np.clip(x / _L, 0.0, 1.0)))
            bottom_prof = lambda x, _ub=ub, _L=size: float(_ub(np.clip(x / _L, 0.0, 1.0)))
        elif shape_mode == "General (Parabolic)":
            front_prof = make_parabolic_profile(size)
            bottom_prof = front_prof

        def run_sim(method_name):
            if shape_mode == "Sphere":
                return trajectory_sphere(
                    p0=(0, 0), v0=(vx0, vy0), mass=mass, radius=size, h=h, method=method_name
                )
            return trajectory_general(
                p0=(0, 0), v0=(vx0, vy0), mass=mass, length=size,
                front_profile=front_prof, bottom_profile=bottom_prof,
                h=h, method=method_name
            )

        try:
            df_rk4 = run_sim("rk4") if method_mode in ("RK4", "Compare Both") else None
            df_euler = run_sim("euler") if method_mode in ("Euler", "Compare Both") else None
        except Exception as exc:
            stats_text.set_text(f"Simulation error:\n{exc}")
            fig.canvas.draw_idle()
            return

        # 1. Update Trajectory Lines
        visible_dfs = []
        if df_rk4 is not None:
            line_traj_rk4.set_data(df_rk4["X Position (m)"], df_rk4["Y Position (m)"])
            line_traj_rk4.set_visible(True)
            visible_dfs.append(df_rk4)
        else:
            line_traj_rk4.set_visible(False)

        if df_euler is not None:
            line_traj_euler.set_data(df_euler["X Position (m)"], df_euler["Y Position (m)"])
            line_traj_euler.set_visible(True)
            visible_dfs.append(df_euler)
        else:
            line_traj_euler.set_visible(False)

        visible_lines = [l for l in (line_traj_rk4, line_traj_euler) if l.get_visible()]
        ax_traj.legend(handles=visible_lines, loc="upper right", fontsize=9)

        # 2. Resize Trajectory View Based on Setting
        if view_mode != "Lock View":
            x_min = min(0.0, *(df["X Position (m)"].min() for df in visible_dfs))
            x_max = max(1.0, *(df["X Position (m)"].max() for df in visible_dfs))
            y_max = max(1.0, *(df["Y Position (m)"].max() for df in visible_dfs))

            if view_mode == "1:1 Scale":
                ax_traj.set_aspect("equal", adjustable="datalim")
            else:
                ax_traj.set_aspect("auto")

            x_pad = 0.04 * (x_max - x_min)
            ax_traj.set_xlim(x_min - x_pad, x_max + x_pad)
            ax_traj.set_ylim(0.0, y_max * 1.28)

        # 3. Update Velocity Plot (shows RK4, Euler, or both)
        if df_rk4 is not None:
            line_vx_rk4.set_data(df_rk4["Time (s)"], df_rk4["X Velocity (m/s)"])
            line_vy_rk4.set_data(df_rk4["Time (s)"], df_rk4["Y Velocity (m/s)"])
            line_vx_rk4.set_visible(True)
            line_vy_rk4.set_visible(True)
        else:
            line_vx_rk4.set_visible(False)
            line_vy_rk4.set_visible(False)

        if df_euler is not None:
            line_vx_euler.set_data(df_euler["Time (s)"], df_euler["X Velocity (m/s)"])
            line_vy_euler.set_data(df_euler["Time (s)"], df_euler["Y Velocity (m/s)"])
            line_vx_euler.set_visible(True)
            line_vy_euler.set_visible(True)
        else:
            line_vx_euler.set_visible(False)
            line_vy_euler.set_visible(False)

        visible_vel_lines = [
            l for l in (line_vx_rk4, line_vy_rk4, line_vx_euler, line_vy_euler) if l.get_visible()
        ]
        ax_vel.legend(
            handles=visible_vel_lines,
            loc="upper right",
            fontsize=8,
            ncol=2 if len(visible_vel_lines) > 2 else 1,
        )
        ax_vel.set_title(
            "Velocity vs Time (RK4 vs Euler)" if method_mode == "Compare Both"
            else f"Velocity vs Time ({method_mode})"
        )
        ax_vel.relim(visible_only=True)
        ax_vel.autoscale_view()

        # 4. Update Stats Box
        primary_df = df_rk4 if df_rk4 is not None else df_euler
        rng = primary_df["X Position (m)"].iloc[-1]
        max_h = primary_df["Y Position (m)"].max()
        t_flight = primary_df["Time (s)"].iloc[-1]
        lines = [
            f"Shape:       {shape_mode}",
            f"Range:       {rng:.2f} m",
            f"Max Height:  {max_h:.2f} m",
            f"Flight Time: {t_flight:.2f} s",
        ]
        if shape_mode != "Sphere":
            lines.append(
                f"Cd(f/b):     {primary_df.attrs['Cdf']:.2f} / {primary_df.attrs['Cdb']:.2f}"
            )
        if df_rk4 is not None and df_euler is not None:
            diff_x = abs(df_rk4["X Position (m)"].iloc[-1] - df_euler["X Position (m)"].iloc[-1])
            lines.append(f"|RK4-Euler|: {diff_x:.3f} m")
        stats_text.set_text("\n".join(lines))

        # 5. Update Shape Cross-Section Preview
        ax_shape.clear()
        if shape_mode == "Sphere":
            theta = np.linspace(0, 2 * np.pi, 200)
            ax_shape.fill(size * np.cos(theta), size * np.sin(theta), alpha=0.35, color="#1f77b4")
            ax_shape.plot(size * np.cos(theta), size * np.sin(theta), color="#1f77b4", lw=1.8)
            ax_shape.set_aspect("equal", adjustable="datalim")
            ax_shape.set_title(f"Shape Preview: Sphere (r = {size:.2f} m)", fontsize=10)
            ax_shape.set_xlabel("x (m)")
            ax_shape.set_ylabel("y (m)")
        else:
            xs = np.linspace(0, size, 150)
            yf = np.array([front_prof(x) for x in xs])
            yb = np.array([bottom_prof(x) for x in xs])
            ax_shape.fill_between(xs, -yf, yf, alpha=0.25, color="#1f77b4", label="Front profile")
            ax_shape.plot(xs, yf, color="#1f77b4", lw=1.5)
            ax_shape.plot(xs, -yf, color="#1f77b4", lw=1.5)
            if shape_mode == "General (Random)":
                ax_shape.plot(xs, yb, color="#ff7f0e", lw=1.3, ls="--", label="Bottom profile")
                ax_shape.plot(xs, -yb, color="#ff7f0e", lw=1.3, ls="--")
                ax_shape.legend(loc="upper right", fontsize=7)
            ax_shape.set_title(f"Profile Preview (L = {size:.2f} m)", fontsize=10)
            ax_shape.set_xlabel("Length (m)")
            ax_shape.set_ylabel("Half-width (m)")
        ax_shape.grid(True, alpha=0.35)

        fig.canvas.draw_idle()

    def on_new_random(_event):
        n_pts = int(s_points.val)
        state["unit_front"] = generate_random_profile(1.0, num_points=n_pts)
        state["unit_bottom"] = generate_random_profile(1.0, num_points=n_pts)
        if r_shape.value_selected != "General (Random)":
            r_shape.set_active(1)
        else:
            update()

    def on_reset(_event):
        s_speed.reset()
        s_angle.reset()
        s_mass.reset()
        s_size.reset()
        s_step.reset()
        s_points.reset()

    def on_benchmark(_event):
        run_benchmarks()

    for slider in (s_speed, s_angle, s_mass, s_size, s_step):
        slider.on_changed(update)

    s_points.on_changed(on_new_random)
    
    r_shape.on_clicked(update)
    r_method.on_clicked(update)
    r_view.on_clicked(update)
    btn_random.on_clicked(on_new_random)
    btn_reset.on_clicked(on_reset)
    btn_bench.on_clicked(on_benchmark)

    update()
    plt.show()


if __name__ == "__main__":
    launch_widget()
