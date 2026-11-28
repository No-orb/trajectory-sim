import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.integrate import quad

# Physical Constants
RHO = 1.225  # Air density at sea level (kg/m^3)
G = 9.807    # Gravitational acceleration (m/s^2)

# Typical Drag Coefficients for Reference Shapes
CD_SHAPES = {
    "sphere": 0.47,
    "cube": 1.05,
    "cylinder": 0.82,
    "cone": 0.50,
    "plate": 1.28,
    "half_sphere": 0.42,
}


# ==========================================
# Numerical Integrators
# ==========================================

def euler_step(state, h, deriv):
    #Advance state by one step h using Euler's method.
    return state + h * deriv(state)


def rk4_step(state, h, deriv):
   #Advance state by one step h using 4th-order Runge-Kutta (RK4)
    k1 = deriv(state)
    k2 = deriv(state + (h / 2) * k1)
    k3 = deriv(state + (h / 2) * k2)
    k4 = deriv(state + h * k3)
    return state + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def _get_integrator(method):
    method_key = method.strip().lower()
    if method_key == "rk4":
        return rk4_step, "RK4"
    if method_key == "euler":
        return euler_step, "Euler"
    raise ValueError(f"Unsupported method '{method}'. Choose 'rk4' or 'euler'.")


# ==========================================
# Profile & Aerodynamic Helpers, the previous one that Evan made
# ==========================================

def generate_random_profile(length, num_points=6):
    """
    Generate a random smooth aerodynamic half-thickness profile over [0, length].
    Returns a callable CubicSpline function f(x).
    """
    if length <= 0:
        raise ValueError("length must be positive")
    if num_points < 3:
        raise ValueError("num_points must be at least 3")

    x_coords = np.linspace(0, length, num_points)
    y_coords = np.random.uniform(0.2, 2.5, num_points)

    # Taper front and back endpoints to 0
    y_coords[0] = 0.0
    y_coords[-1] = 0.0

    return CubicSpline(x_coords, y_coords, bc_type="clamped")


def calculate_profile_area(profile, length):
    """
    Compute the full symmetric area of a profile f(x) over [0, length].
    """
    area_half, _ = quad(lambda x: abs(profile(float(x))), 0.0, length)
    return 2.0 * area_half


def estimate_cd(profile, length, area):
    """
    Estimate the drag coefficient of an arbitrary profile f(x) based on
    its fullness (bluntness) and thickness-to-length ratio.
    """
    x_values = np.linspace(0.0, length, 200)
    max_y = max(abs(profile(float(x))) for x in x_values)
    max_thickness = 2.0 * max_y  # Symmetric about the centerline

    if max_thickness == 0:
        return 0.05

    bound_area = length * max_thickness
    fullness = area / bound_area
    thickness_ratio = max_thickness / length

    return 0.15 + (0.75 * fullness) + (0.2 * min(thickness_ratio, 1.0))


def calculate_drag_force(v_x, v_y, rho, A_front, A_bottom, Cdf, Cdb):
    """
    Calculate the (Fx, Fy) drag force vector using directional cosine weighting
    between the front and bottom profile areas and drag coefficients.
    """
    v_mag = math.hypot(v_x, v_y)
    if v_mag == 0:
        return 0.0, 0.0

    cos_theta = abs(v_x) / v_mag
    sin_theta = abs(v_y) / v_mag

    CdA = (Cdf * A_front * cos_theta) + (Cdb * A_bottom * sin_theta)
    F_drag = 0.5 * rho * CdA * (v_mag ** 2)

    F_drag_x = -F_drag * (v_x / v_mag)
    F_drag_y = -F_drag * (v_y / v_mag)
    return F_drag_x, F_drag_y


# ==========================================
# Simulation & Plotting
# ==========================================

def _integrate_trajectory(p0, v0, deriv, h, method="rk4", stop_height=0.0, max_steps=100000):
    if h <= 0:
        raise ValueError("h must be positive")

    step_fn, method_label = _get_integrator(method)

    state = np.array([*p0, *v0], dtype=float)
    positions = [state[:2].copy()]
    velocities = [state[2:].copy()]
    times = [0.0]

    t = 0.0
    for _ in range(max_steps):
        previous = state.copy()
        state = step_fn(state, h, deriv)
        t_next = t + h

        # Ground collision with linear interpolation back to stop_height
        if state[1] <= stop_height:
            denom = previous[1] - state[1]
            alpha = (previous[1] - stop_height) / denom if denom != 0 else 0.0

            hit_state = previous + alpha * (state - previous)
            hit_state[1] = stop_height

            positions.append(hit_state[:2].copy())
            velocities.append(hit_state[2:].copy())
            times.append(t + alpha * h)
            break

        positions.append(state[:2].copy())
        velocities.append(state[2:].copy())
        times.append(t_next)
        t = t_next
    else:
        raise RuntimeError("Maximum steps exceeded without reaching stop_height")

    p = np.array(positions)
    v = np.array(velocities)
    t_arr = np.array(times)

    table = pd.DataFrame({
        "Time (s)": t_arr,
        "X Position (m)": p[:, 0],
        "Y Position (m)": p[:, 1],
        "X Velocity (m/s)": v[:, 0],
        "Y Velocity (m/s)": v[:, 1],
    })
    table.attrs["method"] = method_label
    return table


def plot_trajectory(table, title_prefix="Projectile"):
    
    method_label = table.attrs.get("method", "")
    suffix = f" - {method_label}" if method_label else ""

    # Graph 1: Trajectory
    plt.figure(figsize=(10, 6))
    plt.plot(table["X Position (m)"], table["Y Position (m)"])
    plt.title(f"{title_prefix} Trajectory{suffix}")
    plt.xlabel("Horizontal Distance (m)")
    plt.ylabel("Height (m)")
    plt.grid()
    plt.show()

    # Graph 2: Velocity vs Time
    plt.figure(figsize=(10, 6))
    plt.plot(table["Time (s)"], table["X Velocity (m/s)"], label="Horizontal Velocity")
    plt.plot(table["Time (s)"], table["Y Velocity (m/s)"], label="Vertical Velocity")
    plt.title(f"{title_prefix} Velocity vs Time{suffix}")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.legend()
    plt.grid()
    plt.show()


# ==========================================
# Trajectory Functions
# ==========================================

def trajectory_sphere(
    p0=(0, 0),
    v0=(10, 10),
    mass=3.0,
    radius=0.5,
    h=0.01,
    method="rk4",
    cd=CD_SHAPES["sphere"],
    rho=RHO,
    g=G,
    stop_height=0.0,
    max_steps=100000,
    plot=False,
):
    """
    Simulate the 2D trajectory of a sphere with quadratic air drag.

    Parameters
    ----------
    method : str
        Integration method: 'rk4' or 'euler'.
    """
    if mass <= 0:
        raise ValueError("mass must be positive")
    if radius < 0:
        raise ValueError("radius cannot be negative")

    area = np.pi * (radius ** 2)

    def deriv(state):
        _, _, vx, vy = state
        speed = np.hypot(vx, vy)
        drag_factor = 0.5 * cd * rho * area * speed / mass
        ax = -drag_factor * vx
        ay = -g - drag_factor * vy
        return np.array([vx, vy, ax, ay])

    table = _integrate_trajectory(p0, v0, deriv, h, method=method,
                                  stop_height=stop_height, max_steps=max_steps)

    if plot:
        plot_trajectory(table, title_prefix="Sphere")

    return table


def trajectory_general(
    p0=(0, 0),
    v0=(10, 10),
    mass=3.0,
    length=2.0,
    front_profile=None,
    bottom_profile=None,
    h=0.01,
    method="rk4",
    rho=RHO,
    g=G,
    stop_height=0.0,
    max_steps=100000,
    plot=False,
):
    """
    Simulate the 2D trajectory of a body defined by random or arbitrary
    callable profiles f(x) over [0, length].

    Parameters
    ----------
    front_profile : callable or None
        Function f(x) giving half-thickness along [0, length] facing horizontal flow.
        If both front_profile and bottom_profile are None, random profiles are generated.
    bottom_profile : callable or None
        Function f(x) giving half-thickness along [0, length] facing vertical flow.
        If omitted while front_profile is provided, defaults to front_profile.
    method : str
        Integration method: 'rk4' or 'euler'.
    """
    if mass <= 0:
        raise ValueError("mass must be positive")
    if length <= 0:
        raise ValueError("length must be positive")

   # Defaulting to a profile if it exists
    if front_profile is None and bottom_profile is None:
        front_profile = generate_random_profile(length)
        bottom_profile = generate_random_profile(length)
    elif front_profile is not None and bottom_profile is None:
        bottom_profile = front_profile
    elif bottom_profile is not None and front_profile is None:
        front_profile = bottom_profile

    if not callable(front_profile) or not callable(bottom_profile):
        raise TypeError("front_profile and bottom_profile must be callable functions")

    A_front = calculate_profile_area(front_profile, length)
    A_bottom = calculate_profile_area(bottom_profile, length)

    Cdf = estimate_cd(front_profile, length, A_front)
    Cdb = estimate_cd(bottom_profile, length, A_bottom)

    def deriv(state):
        _, _, vx, vy = state
        F_drag_x, F_drag_y = calculate_drag_force(vx, vy, rho, A_front, A_bottom, Cdf, Cdb)
        ax = F_drag_x / mass
        ay = -g + (F_drag_y / mass)
        return np.array([vx, vy, ax, ay])

    table = _integrate_trajectory(p0, v0, deriv, h, method=method,
                                  stop_height=stop_height, max_steps=max_steps)
    table.attrs.update({
        "A_front": A_front,
        "A_bottom": A_bottom,
        "Cdf": Cdf,
        "Cdb": Cdb,
    })

    if plot:
        plot_trajectory(table, title_prefix="General Profile")

    return table


# ==========================================
#  Usage
# ==========================================

if __name__ == "__main__":
    # 1. Sphere using RK4 vs Euler
    sphere_rk4 = trajectory_sphere(p0=(0, 0), v0=(10, 10), mass=3, radius=0.5, h=0.01, method="rk4", plot=True)
    sphere_euler = trajectory_sphere(p0=(0, 0), v0=(10, 10), mass=3, radius=0.5, h=0.01, method="euler")
    print("Sphere (RK4) final row:\n", sphere_rk4.tail(1))
    print("Sphere (Euler) final row:\n", sphere_euler.tail(1))

    # 2. General trajectory with a random profile (generated automatically)
    random_df = trajectory_general(p0=(0, 0), v0=(10, 10), mass=3, length=1.8, h=0.01, method="rk4", plot=True)
    print("\nRandom profile attrs:", random_df.attrs)

    # 3. General trajectory with an arbitrary custom function f(x)
    def parabolic_profile(x, length=2.0):
        # Symmetric half-width parabola tapering to 0 at x=0 and x=length
        return 0.8 * (1.0 - ((x - length / 2) / (length / 2)) ** 2)

    custom_df = trajectory_general(
        p0=(0, 0),
        v0=(15, 12),
        mass=4.0,
        length=2.0,
        front_profile=parabolic_profile,
        bottom_profile=lambda x: 0.4 * math.sin(math.pi * x / 2.0),
        h=0.01,
        method="euler",
        plot=True,
    )
    print("\nCustom profile final row:\n", custom_df.tail(1))