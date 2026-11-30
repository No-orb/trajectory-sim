import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from trajectory_simulator import (
    trajectory_sphere,
    trajectory_general,
    generate_random_profile,
)


def time_function(fn, repeats=20, **kwargs):
    """Run fn(**kwargs) multiple times with plot=False and return mean/std time in ms."""
    kwargs["plot"] = False
    times_ms = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn(**kwargs)
        end = time.perf_counter()
        times_ms.append((end - start) * 1000.0)
    return np.mean(times_ms), np.std(times_ms), result


def run_benchmarks():
    step_sizes = [0.2, 0.1, 0.05, 0.025, 0.0125, .00625]
    p0 = (0, 0)
    v0 = (20, 20)
    mass = 3.0

    # ---------------------------------------------------------
    # 1. SPHERE BENCHMARK (Accuracy + Speed)
    # ---------------------------------------------------------
    ref_sphere = trajectory_sphere(
        p0=p0, v0=v0, mass=mass, radius=0.5,
        h=1e-4, method="rk4", max_steps=1_000_000, plot=False
    )
    ref_sphere_x = ref_sphere["X Position (m)"].iloc[-1]
    ref_sphere_t = ref_sphere["Time (s)"].iloc[-1]

    sphere_rows = []
    for method in ["euler", "rk4"]:
        for h in step_sizes:
            mean_ms, std_ms, df = time_function(
                trajectory_sphere,
                repeats=15,
                p0=p0, v0=v0, mass=mass, radius=0.5,
                h=h, method=method
            )
            land_x = df["X Position (m)"].iloc[-1]
            flight_t = df["Time (s)"].iloc[-1]

            sphere_rows.append({
                "Model": "Sphere",
                "Method": method.upper(),
                "h (s)": h,
                "Steps": len(df) - 1,
                "Avg Time (ms)": round(mean_ms, 3),
                "Std (ms)": round(std_ms, 3),
                "Range Error (m)": abs(land_x - ref_sphere_x),
                "Flight Time Error (s)": abs(flight_t - ref_sphere_t),
            })

    sphere_bench = pd.DataFrame(sphere_rows)
    print("\n=== SPHERE BENCHMARK ===")
    print(sphere_bench.to_string(index=False))

    # ---------------------------------------------------------
    # 2. GENERAL PROFILE BENCHMARK (Fixed random seed for fair comparison)
    # ---------------------------------------------------------
    np.random.seed(42)
    length = 2.0
    front_prof = generate_random_profile(length)
    bottom_prof = generate_random_profile(length)

    ref_gen = trajectory_general(
        p0=p0, v0=v0, mass=mass, length=length,
        front_profile=front_prof, bottom_profile=bottom_prof,
        h=1e-4, method="rk4", max_steps=1_000_000, plot=False
    )
    ref_gen_x = ref_gen["X Position (m)"].iloc[-1]
    ref_gen_t = ref_gen["Time (s)"].iloc[-1]

    gen_rows = []
    for method in ["euler", "rk4"]:
        for h in step_sizes:
            mean_ms, std_ms, df = time_function(
                trajectory_general,
                repeats=15,
                p0=p0, v0=v0, mass=mass, length=length,
                front_profile=front_prof, bottom_profile=bottom_prof,
                h=h, method=method
            )
            land_x = df["X Position (m)"].iloc[-1]
            flight_t = df["Time (s)"].iloc[-1]

            gen_rows.append({
                "Model": "General",
                "Method": method.upper(),
                "h (s)": h,
                "Steps": len(df) - 1,
                "Avg Time (ms)": round(mean_ms, 3),
                "Std (ms)": round(std_ms, 3),
                "Range Error (m)": abs(land_x - ref_gen_x),
                "Flight Time Error (s)": abs(flight_t - ref_gen_t),
            })

    gen_bench = pd.DataFrame(gen_rows)
    print("\n=== GENERAL PROFILE BENCHMARK ===")
    print(gen_bench.to_string(index=False))

    # ---------------------------------------------------------
    # 3. PLOTS: Accuracy vs Step Size & Runtime vs Step Size
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for method in ["EULER", "RK4"]:
        sub = sphere_bench[sphere_bench["Method"] == method]
        axes[0].loglog(sub["h (s)"], sub["Range Error (m)"].clip(lower=1e-15), marker="o", label=f"Sphere - {method}")
        axes[1].loglog(sub["h (s)"], sub["Avg Time (ms)"], marker="o", label=f"Sphere - {method}")

        sub_g = gen_bench[gen_bench["Method"] == method]
        axes[0].loglog(sub_g["h (s)"], sub_g["Range Error (m)"].clip(lower=1e-15), marker="s", linestyle="--", label=f"General - {method}")
        axes[1].loglog(sub_g["h (s)"], sub_g["Avg Time (ms)"], marker="s", linestyle="--", label=f"General - {method}")

    axes[0].set_title("Accuracy: Range Error vs Step Size (h)")
    axes[0].set_xlabel("Step Size h (s)")
    axes[0].set_ylabel("Absolute Range Error (m)")
    axes[0].invert_xaxis()
    axes[0].grid(True, which="both", ls="--", alpha=0.5)

    h_ref = np.array(step_sizes)
    e_euler0 = sphere_bench[sphere_bench["Method"] == "EULER"]["Range Error (m)"].iloc[0]
    e_rk40 = sphere_bench[sphere_bench["Method"] == "RK4"]["Range Error (m)"].iloc[0]

    axes[0].loglog(h_ref, e_euler0 * (h_ref / h_ref[0]) ** 1, "k:", alpha=0.6, label="Ref $O(h^1)$ (2x per halving)")
    axes[0].loglog(h_ref, e_rk40 * (h_ref / h_ref[0]) ** 4, "k-.", alpha=0.6, label="Ref $O(h^4)$ (16x per halving)")
    axes[0].legend()

    axes[1].set_title("Performance: Runtime vs Step Size (h)")
    axes[1].set_xlabel("Step Size h (s)")
    axes[1].set_ylabel("Average Runtime (ms)")
    axes[1].invert_xaxis()
    axes[1].grid(True, which="both", ls="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_benchmarks()
