import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde
import yaml
import os


def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def apply_paper_plot_style():
    plt.rcParams.update(
        {
            "font.size": 16,
            "font.weight": "bold",
            "axes.labelsize": 18,
            "axes.labelweight": "bold",
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "axes.linewidth": 2.5,
            "xtick.major.width": 2.5,
            "ytick.major.width": 2.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.autolayout": False,
        }
    )


apply_paper_plot_style()


class IzhikevichReservoir:
    def __init__(self, n_neurons, connectivity=0.1, J_scale=15.0, W_in_scale=5e8):
        self.n_neurons = n_neurons
        self.dt = 0.1

        self.C = 100.0
        self.vr = -60.0
        self.v_theta = -40.0
        self.vp = 30.0
        self.k = 0.7
        self.b = -2.0
        self.tau_u = 33.33

        self.tau_s = 6.0
        self.g = 1.0
        self.E = 0.0

        self.v = self.vr * np.ones(n_neurons)
        self.u = 0.0 * np.ones(n_neurons)
        self.s = np.zeros(n_neurons)

        self.W_res = np.zeros((n_neurons, n_neurons))
        for i in range(n_neurons):
            n_connections = int(connectivity * n_neurons)
            pre_synaptic_indices = np.random.choice(
                n_neurons, n_connections, replace=False
            )
            self.W_res[i, pre_synaptic_indices] = J_scale * np.random.randn(
                n_connections
            )

        np.fill_diagonal(self.W_res, 0)

        self.W_in = np.zeros(n_neurons)
        n_input_neurons = int(0.2 * n_neurons)
        input_indices = np.random.choice(n_neurons, n_input_neurons, replace=False)
        self.W_in[input_indices] = W_in_scale

    def simulate(self, T, I_ext_signal):
        n_timesteps = int(T / self.dt)

        self.v = self.vr * np.ones(self.n_neurons)
        self.u = 0.0 * np.ones(self.n_neurons)
        self.s = np.zeros(self.n_neurons)

        spike_raster = []
        spikes = np.zeros((self.n_neurons, n_timesteps))

        for t in range(n_timesteps):
            fired_indices = np.where(self.v >= self.vp)[0]
            if len(fired_indices) > 0:
                self.v[fired_indices] = self.vr
                self.u[fired_indices] += 1.0

                for neuron_idx in fired_indices:
                    spike_raster.append((t * self.dt, neuron_idx))
                spikes[fired_indices, t] = 1.0

            I_syn = self.g * self.s * (self.E - self.v)
            I_total = I_syn + I_ext_signal[t] * self.W_in

            dv = (
                self.k * (self.v - self.vr) * (self.v - self.v_theta) - self.u + I_total
            ) / self.C
            self.v += dv * self.dt

            du = (self.b * (self.v - self.vr) - self.u) / self.tau_u
            self.u += du * self.dt

            J_r = self.W_res @ spikes[:, t]
            ds = (-self.s + J_r) / self.tau_s
            self.s += ds * self.dt

        firing_rates = (
            gaussian_filter1d(spikes, sigma=100, axis=1) / self.dt * 1000
        )

        return firing_rates, spike_raster


def build_time_delay_features(
    states, dt, n_lags, tau_ms, mode="uniform", random_low=1, random_high=8
):
    n_neurons, n_steps = states.shape
    tau_steps = max(1, int(round(tau_ms / dt)))

    if mode == "uniform":
        lag_spec = np.tile(np.arange(n_lags, dtype=int), (n_neurons, 1))
    elif mode == "random":
        lag_spec = np.random.randint(
            random_low, random_high + 1, size=(n_neurons, n_lags)
        )
        lag_spec[:, 0] = 0
    else:
        raise ValueError("LAG_MODE must be 'uniform' or 'random'.")

    max_lag = int(lag_spec.max())
    valid_start = max_lag * tau_steps
    n_valid = n_steps - valid_start
    if n_valid <= 0:
        raise ValueError(
            "Time series too short for given delays. Reduce N_LAGS or TAU_MS."
        )

    feat_list = []
    for i in range(n_neurons):
        for j in range(n_lags):
            delay = lag_spec[i, j] * tau_steps
            feat_list.append(states[i, valid_start - delay : n_steps - delay])
    X_delayed = np.vstack(feat_list)
    return X_delayed, valid_start, tau_steps, lag_spec


def train_readout(reservoir_states, target_signal, regularization_alpha):
    X = reservoir_states
    y = target_signal

    identity_matrix = np.identity(X.shape[0])
    A = X @ X.T + regularization_alpha * identity_matrix
    B = X @ y
    W_out_T = np.linalg.solve(A, B)
    W_out = W_out_T.T

    return W_out


def predict_output(reservoir_states, W_out):
    return W_out @ reservoir_states


def run_and_evaluate(
    W_in_scale,
    n_neurons,
    sim_time,
    dt,
    full_input_signal,
    target_signal,
    plot_results=False,
    use_time_delay=False,
    n_lags=5,
    tau_ms=0.5,
    lag_mode="uniform",
    random_lag_low=1,
    random_lag_high=8,
    regularization_alpha=1e-4,
    train_start_ms=100,
    train_end_ms=500,
    test_start_ms=620,
    test_duration_ms=380,
    return_data_only=False,
    seed=42,
):
    np.random.seed(seed)

    n_timesteps = int(sim_time / dt)

    reservoir = IzhikevichReservoir(n_neurons=n_neurons, W_in_scale=W_in_scale)
    reservoir_states, spike_raster = reservoir.simulate(sim_time, full_input_signal)

    valid_start = 0
    if use_time_delay:
        X_delayed, valid_start, tau_steps, lag_spec = build_time_delay_features(
            reservoir_states,
            dt,
            n_lags,
            tau_ms,
            mode=lag_mode,
            random_low=random_lag_low,
            random_high=random_lag_high,
        )
        D_eff = X_delayed.shape[0]
        print(
            f"[TDRC] D_eff = {D_eff} = n_neurons({n_neurons}) * N_LAGS({n_lags}), "
            f"valid_start = {valid_start} steps (~{valid_start*dt:.2f} ms)"
        )

        if valid_start >= int(train_end_ms / dt):
            print(
                f"WARNING: valid_start ({valid_start*dt:.2f} ms) invades training window! "
                f"Consider reducing TAU_MS or N_LAGS."
            )

        X_full = X_delayed
    else:
        X_full = reservoir_states
        D_eff = n_neurons

    train_start_idx = int(train_start_ms / dt)
    train_end_idx = int(train_end_ms / dt)

    train_start_idx = max(train_start_idx, valid_start)

    if use_time_delay:
        X_train = X_full[:, train_start_idx - valid_start : train_end_idx - valid_start]
    else:
        X_train = X_full[:, train_start_idx:train_end_idx]

    target_output_train = np.zeros(n_timesteps)
    train_target_duration = int((train_end_ms - train_start_ms - 20) / dt)
    target_output_train[int(120 / dt) : int(120 / dt) + train_target_duration] = (
        target_signal[:train_target_duration]
    )
    train_target = target_output_train[train_start_idx:train_end_idx]

    assert (
        X_train.ndim == 2 and X_train.shape[1] == train_end_idx - train_start_idx
    ), f"X_train shape mismatch: {X_train.shape} vs expected ({D_eff}, {train_end_idx - train_start_idx})"

    W_out = train_readout(X_train, train_target, regularization_alpha)

    assert (
        W_out.shape[0] == X_train.shape[0]
    ), f"W_out shape mismatch: {W_out.shape} vs X_train[0]={X_train.shape[0]}"

    if use_time_delay:
        predicted_output_delayed = W_out @ X_full
        predicted_output = np.full(n_timesteps, np.nan)
        predicted_output[valid_start:] = predicted_output_delayed
    else:
        predicted_output = W_out @ X_full

    test_start_idx = int(test_start_ms / dt)
    test_duration = int(test_duration_ms / dt)
    test_end_idx = test_start_idx + test_duration

    target_output_test = np.zeros(n_timesteps)
    if test_end_idx <= n_timesteps:
        target_output_test[test_start_idx:test_end_idx] = target_signal[:test_duration]

    if use_time_delay and test_start_idx < valid_start:
        mse_start = max(test_start_idx, valid_start)
        mse = np.mean(
            (
                predicted_output[mse_start:test_end_idx]
                - target_output_test[mse_start:test_end_idx]
            )
            ** 2
        )
    else:
        mse = np.mean(
            (
                predicted_output[test_start_idx:test_end_idx]
                - target_output_test[test_start_idx:test_end_idx]
            )
            ** 2
        )

    if plot_results and not return_data_only:
        time_points = np.linspace(0, sim_time, n_timesteps)
        plot_final_results(
            time_points,
            full_input_signal,
            spike_raster,
            target_output_train,
            predicted_output,
            dt,
            use_time_delay=use_time_delay,
            n_neurons=n_neurons,
            n_lags=n_lags,
            tau_ms=tau_ms,
            lag_mode=lag_mode,
            valid_start=valid_start,
            W_in_scale=W_in_scale,
            mse=mse,
        )

    if return_data_only:
        return mse, predicted_output, target_output_train, spike_raster, valid_start

    return mse


def plot_final_results(
    time_points,
    full_input_signal,
    spike_raster,
    target_output_train,
    predicted_output,
    dt,
    use_time_delay=False,
    n_neurons=40,
    n_lags=1,
    tau_ms=0.0,
    lag_mode="uniform",
    valid_start=0,
    W_in_scale=None,
    mse=None,
):
    apply_paper_plot_style()
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 2.4])

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(time_points, full_input_signal, "k-", lw=2.5)
    ax1.set_ylabel("Input signal", fontsize=18, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_linewidth(2.5)
    ax1.spines["bottom"].set_linewidth(2.5)
    ax1.get_xaxis().set_visible(False)
    ax1.margins(x=0)
    for label in ax1.get_yticklabels():
        label.set_fontweight("bold")

    ax3 = fig.add_subplot(gs[1], sharex=ax1)

    target_smoothed = gaussian_filter1d(target_output_train, sigma=50)
    predicted_smoothed = gaussian_filter1d(predicted_output, sigma=50)

    ax3.plot(
        time_points,
        target_smoothed,
        "gray",
        ls="--",
        lw=2,
        label=r"Target $y(t)$",
    )
    ax3.plot(
        time_points,
        predicted_smoothed,
        "r-",
        lw=2.5,
        label=r"Model output $\hat{y}(t)$",
    )

    ax3.set_xlabel("Time (ms)", fontsize=20, fontweight="bold")
    ax3.set_ylabel(r"$y$", fontsize=20, fontweight="bold")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_linewidth(2.5)
    ax3.spines["bottom"].set_linewidth(2.5)
    ax3.margins(x=0)
    for label in ax3.get_xticklabels():
        label.set_fontweight("bold")
    for label in ax3.get_yticklabels():
        label.set_fontweight("bold")

    ax3.axvspan(120, 500, color="blue", alpha=0.10, label="_nolegend_")
    ax3.axvspan(620, 1000, color="green", alpha=0.10, label="_nolegend_")

    ymin, ymax = ax3.get_ylim()
    y_text = ymax - 0.05 * (ymax - ymin)
    ax3.text(
        (120 + 500) / 2,
        y_text,
        "Training",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="none"
        ),
    )
    ax3.text(
        (620 + 1000) / 2,
        y_text,
        "Testing",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="none"
        ),
    )

    if use_time_delay:
        param_text = (
            rf"$N_{{\mathrm{{neurons}}}}$={n_neurons}"
            + "\n"
            + rf"$\tau$={tau_ms:g}"
            + "\n"
            + rf"$N_{{\mathrm{{lag}}}}$={n_lags}"
        )
    else:
        param_text = rf"$N_{{\mathrm{{neurons}}}}$={n_neurons}"

    ax3.text(
        0.02,
        0.02,
        param_text,
        transform=ax3.transAxes,
        ha="left",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            alpha=0.9,
            edgecolor="gray",
            linewidth=1.5,
        ),
    )

    plt.tight_layout()

    if W_in_scale is not None:
        mode_suffix = "TDRC" if use_time_delay else "baseline"
        if use_time_delay:
            filename = f"figures/reservoir_results_{mode_suffix}_Wscale_{W_in_scale:.2e}_lags_{n_lags}_tau_{tau_ms}ms.png"
        else:
            filename = (
                f"figures/reservoir_results_{mode_suffix}_Wscale_{W_in_scale:.2e}.png"
            )

        os.makedirs("figures", exist_ok=True)
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"图片已保存为: {filename}")

    plt.show()


def plot_comparison_results(
    time_points,
    full_input_signal,
    target_output_train,
    predicted_baseline,
    predicted_tdrc,
    dt,
    n_neurons,
    n_lags,
    tau_ms,
    W_in_scale,
    mse_baseline,
    mse_tdrc,
):
    apply_paper_plot_style()
    fig = plt.figure(figsize=(14, 9))

    gs = fig.add_gridspec(
        3, 1, height_ratios=[1, 1.6, 1.6], hspace=0.15, top=0.96, bottom=0.06
    )

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(time_points, full_input_signal, "k-", lw=2.5)
    ax1.set_ylabel("Input signal", fontsize=20, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_linewidth(2.5)
    ax1.spines["bottom"].set_linewidth(2.5)
    ax1.get_xaxis().set_visible(False)
    ax1.margins(x=0)
    for label in ax1.get_yticklabels():
        label.set_fontweight("bold")

    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    target_smoothed = gaussian_filter1d(target_output_train, sigma=50)
    predicted_baseline_smoothed = gaussian_filter1d(predicted_baseline, sigma=50)

    ax2.plot(
        time_points,
        target_smoothed,
        "gray",
        ls="--",
        lw=2.5,
        label=r"Target $y(t)$",
    )
    ax2.plot(
        time_points,
        predicted_baseline_smoothed,
        "r-",
        lw=3,
        label=r"Model output $\hat{y}(t)$",
    )

    ax2.set_ylabel(r"$y$ (Baseline)", fontsize=20, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_linewidth(2.5)
    ax2.spines["bottom"].set_linewidth(2.5)
    ax2.get_xaxis().set_visible(False)
    ax2.margins(x=0)
    for label in ax2.get_yticklabels():
        label.set_fontweight("bold")

    ax2.axvspan(120, 500, color="blue", alpha=0.10, label="_nolegend_")
    ax2.axvspan(620, 1000, color="green", alpha=0.10, label="_nolegend_")

    ymin, ymax = ax2.get_ylim()
    y_text = ymax - 0.05 * (ymax - ymin)
    ax2.text(
        (120 + 500) / 2,
        y_text,
        "Training",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="none"
        ),
    )
    ax2.text(
        (620 + 1000) / 2,
        y_text,
        "Testing",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="none"
        ),
    )

    param_text_baseline = (
        rf"$N_{{\mathrm{{neurons}}}}$={n_neurons}" + "\n" + rf"MSE={mse_baseline:.6f}"
    )
    ax2.text(
        0.02,
        0.02,
        param_text_baseline,
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            alpha=0.9,
            edgecolor="gray",
            linewidth=1.5,
        ),
    )

    ax3 = fig.add_subplot(gs[2], sharex=ax1)

    predicted_tdrc_smoothed = gaussian_filter1d(predicted_tdrc, sigma=50)

    ax3.plot(
        time_points,
        target_smoothed,
        "gray",
        ls="--",
        lw=2.5,
        label=r"Target $y(t)$",
    )
    ax3.plot(
        time_points,
        predicted_tdrc_smoothed,
        "b-",
        lw=3,
        label=r"Model output $\hat{y}(t)$",
    )

    ax3.set_xlabel("Time (ms)", fontsize=20, fontweight="bold")
    ax3.set_ylabel(r"$y$ (TDRC)", fontsize=20, fontweight="bold")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_linewidth(2.5)
    ax3.spines["bottom"].set_linewidth(2.5)
    ax3.margins(x=0)
    for label in ax3.get_xticklabels():
        label.set_fontweight("bold")
    for label in ax3.get_yticklabels():
        label.set_fontweight("bold")

    ax3.axvspan(120, 500, color="blue", alpha=0.10, label="_nolegend_")
    ax3.axvspan(620, 1000, color="green", alpha=0.10, label="_nolegend_")

    ymin, ymax = ax3.get_ylim()
    y_text = ymax - 0.05 * (ymax - ymin)
    ax3.text(
        (120 + 500) / 2,
        y_text,
        "Training",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="none"
        ),
    )
    ax3.text(
        (620 + 1000) / 2,
        y_text,
        "Testing",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="none"
        ),
    )

    param_text_tdrc = (
        rf"$N_{{\mathrm{{neurons}}}}$=40"
        + "\n"
        + rf"$\tau$={tau_ms:g} ms"
        + "\n"
        + rf"$N_{{\mathrm{{lag}}}}$={n_lags}"
        + "\n"
        + rf"MSE={mse_tdrc:.6f}"
    )
    ax3.text(
        0.02,
        0.02,
        param_text_tdrc,
        transform=ax3.transAxes,
        ha="left",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            alpha=0.9,
            edgecolor="gray",
            linewidth=1.5,
        ),
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.98])

    if W_in_scale is not None:
        filename = f"figures/comparison_baseline_vs_TDRC_Wscale_{W_in_scale:.2e}_lags_{n_lags}_tau_{tau_ms}ms.png"
        os.makedirs("figures", exist_ok=True)
        plt.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.1)
        print(f"对比图已保存为: {filename}")

    plt.show()


def plot_violin_mse(
    results_dict,
    W_in_scale,
    tau_ms,
    lag_mode,
    num_seeds,
    show_plots=True,
    save_plots=True,
    dpi=300,
):
    apply_paper_plot_style()

    labels = list(results_dict.keys())
    data = [results_dict[label] for label in labels]
    eps = 1e-12
    data_log10 = [np.log10(np.maximum(np.asarray(d, dtype=float), eps)) for d in data]

    fig, ax = plt.subplots(figsize=(10, 6))

    violin_face = "#4C78A8"
    violin_edge = "#1F2D3D"
    median_color = "#1F2D3D"
    max_half_width = 0.33
    global_ymin = float("inf")
    global_ymax = float("-inf")
    for i, dlog in enumerate(data_log10):
        if len(dlog) == 0:
            continue

        dmin = float(np.min(dlog))
        dmax = float(np.max(dlog))
        spread = dmax - dmin
        pad = max(0.25, 0.5 * spread)
        global_ymin = min(global_ymin, dmin - pad)
        global_ymax = max(global_ymax, dmax + pad)
        y = np.linspace(dmin - pad, dmax + pad, 240)

        if len(dlog) < 2 or np.allclose(spread, 0.0):
            width = np.full_like(y, 0.08, dtype=float)
        else:
            kde = gaussian_kde(dlog)
            dens = kde(y)
            dens_max = float(np.max(dens)) if np.max(dens) > 0 else 1.0
            width = (dens / dens_max) * max_half_width

        ax.fill_betweenx(
            y,
            i - width,
            i + width,
            facecolor=violin_face,
            edgecolor=violin_edge,
            alpha=0.65,
            linewidth=1.0,
        )

    quartile1 = []
    medians = []
    quartile3 = []
    means = []
    for d in data_log10:
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        quartile1.append(q1)
        medians.append(med)
        quartile3.append(q3)
        means.append(np.mean(d))

    inds = np.arange(len(labels))

    ax.vlines(inds, quartile1, quartile3, color=median_color, linestyle="-", lw=4)

    ax.scatter(
        inds,
        medians,
        marker="o",
        color="white",
        s=55,
        zorder=5,
        edgecolors=violin_edge,
        linewidths=1.2,
    )

    ax.plot(inds, medians, color=median_color, lw=2.2, zorder=4)

    ax.set_xticks(inds)
    ax.set_xticklabels(labels, fontsize=21, fontweight="bold")
    ax.set_xlabel("Neuron count × lags", fontsize=21, fontweight="bold")
    ax.set_ylabel("Test MSE", fontsize=21, fontweight="bold")

    if not np.isfinite(global_ymin) or not np.isfinite(global_ymax):
        global_ymin, global_ymax = -6.0, 1.0
    ax.set_ylim(global_ymin, global_ymax)
    exp_min = int(np.floor(global_ymin))
    exp_max = int(np.ceil(global_ymax))
    ticks = np.arange(exp_min, exp_max + 1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(
        [rf"$\mathbf{{10^{{{t}}}}}$" for t in ticks], fontsize=17, fontweight="bold"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(2.5)
    ax.spines["bottom"].set_linewidth(2.5)
    ax.grid(True, which="both", axis="y", linestyle="--", linewidth=0.8, alpha=0.25)
    ax.set_axisbelow(True)

    plt.tight_layout()

    if save_plots:
        os.makedirs("figures", exist_ok=True)
        filename = f"figures/violin_mse_tau_{tau_ms}ms_{lag_mode}_seeds{num_seeds}.png"
        plt.savefig(filename, dpi=dpi, bbox_inches="tight")
        print(f"小提琴图已保存为: {filename}")

    if show_plots:
        plt.show()
    else:
        plt.close()


def run_violin_mode(config):
    print("\n" + "=" * 70)
    print("小提琴图模式：多随机种子分布对比")
    print("=" * 70)

    violin_cfg = config["violin_mode"]
    num_seeds = violin_cfg["num_seeds"]
    groups = violin_cfg["groups"]
    base_seed = config["simulation"]["random_seed"]

    SIM_TIME = config["simulation"]["sim_time"]
    DT = config["simulation"]["dt"]
    N_TIMESTEPS = int(SIM_TIME / DT)

    W_IN_SCALE = config["reservoir"]["W_in_scale"]

    TAU_MS = config["tdrc"]["tau_ms"]
    LAG_MODE = config["tdrc"]["lag_mode"]
    RANDOM_LAG_LOW = config["tdrc"]["random_lag_low"]
    RANDOM_LAG_HIGH = config["tdrc"]["random_lag_high"]

    REGULARIZATION_ALPHA = config["training"]["regularization_alpha"]

    time_points = np.linspace(0, SIM_TIME, N_TIMESTEPS)

    train_input_signal = np.zeros(N_TIMESTEPS)
    train_input_signal[
        int(config["input_signal"]["train_pulse_start"] / DT) : int(
            config["input_signal"]["train_pulse_end"] / DT
        )
    ] = 1.0

    test_input_signal = np.zeros(N_TIMESTEPS)
    test_input_signal[
        int(config["input_signal"]["test_pulse_start"] / DT) : int(
            config["input_signal"]["test_pulse_end"] / DT
        )
    ] = 1.0

    full_input_signal = train_input_signal + test_input_signal

    freq1 = config["target_signal"]["freq1"] / 1000
    freq2 = config["target_signal"]["freq2"] / 1000
    base_target_signal = np.sin(2 * np.pi * freq1 * time_points) * np.sin(
        2 * np.pi * freq2 * time_points
    )

    results_dict = {}

    print(f"\n参数组合数: {len(groups)}")
    print(f"每组随机种子数: {num_seeds}")
    print(f"TAU_MS: {TAU_MS} ms")
    print(f"LAG_MODE: {LAG_MODE}")
    print("-" * 70)

    for group in groups:
        n_neurons = group["n_neurons"]
        n_lags = group["n_lags"]
        d_eff = n_neurons * n_lags
        label = f"{n_neurons}×{n_lags}"

        print(f"\n运行组: {label} (D_eff={d_eff})")

        mse_list = []
        for seed_idx in range(num_seeds):
            seed = base_seed + seed_idx + 10

            mse = run_and_evaluate(
                W_in_scale=W_IN_SCALE,
                n_neurons=n_neurons,
                sim_time=SIM_TIME,
                dt=DT,
                full_input_signal=full_input_signal,
                target_signal=base_target_signal,
                plot_results=False,
                use_time_delay=True,
                n_lags=n_lags,
                tau_ms=TAU_MS,
                lag_mode=LAG_MODE,
                random_lag_low=RANDOM_LAG_LOW,
                random_lag_high=RANDOM_LAG_HIGH,
                regularization_alpha=REGULARIZATION_ALPHA,
                train_start_ms=config["training"]["train_start_ms"],
                train_end_ms=config["training"]["train_end_ms"],
                test_start_ms=config["training"]["test_start_ms"],
                test_duration_ms=config["training"]["test_duration_ms"],
                return_data_only=False,
                seed=seed,
            )
            if mse > 1.0:
                print(f"  seed={seed}: MSE={mse:.6f} [排除]")
            else:
                print(f"  seed={seed}: MSE={mse:.6f}")
                mse_list.append(mse)

        results_dict[label] = mse_list

        excluded_count = num_seeds - len(mse_list)
        if len(mse_list) > 0:
            q1, med, q3 = np.percentile(mse_list, [25, 50, 75])
            mean_mse = np.mean(mse_list)
            std_mse = np.std(mse_list)
            print(
                f"  统计: median={med:.6f}, mean={mean_mse:.6f}, std={std_mse:.6f}, IQR=[{q1:.6f}, {q3:.6f}]"
            )
            if excluded_count > 0:
                print(f"  已排除 {excluded_count} 个 MSE > 1 的实验")
        else:
            print(f"  警告: 所有 {num_seeds} 个实验的 MSE 都超过 1，该组无有效数据")

    print("\n" + "-" * 70)
    print("绘制小提琴图...")

    nonempty_results = {k: v for k, v in results_dict.items() if len(v) > 0}
    removed = [k for k, v in results_dict.items() if len(v) == 0]
    if removed:
        print(f"警告: 以下组无有效数据（全部 MSE>1 或无效），已从绘图中剔除: {removed}")
    if not nonempty_results:
        print("错误: 所有组都无有效数据，跳过绘图。")
        return

    plot_violin_mse(
        results_dict=nonempty_results,
        W_in_scale=W_IN_SCALE,
        tau_ms=TAU_MS,
        lag_mode=LAG_MODE,
        num_seeds=num_seeds,
        show_plots=config["plotting"]["show_plots"],
        save_plots=config["plotting"]["save_plots"],
        dpi=config["plotting"]["dpi"],
    )

    print("\n" + "=" * 70)
    print("小提琴图模式完成！")
    print("=" * 70)


if __name__ == "__main__":
    config = load_config("config.yaml")

    np.random.seed(config["simulation"]["random_seed"])

    if config.get("violin_mode", {}).get("enabled", False):
        run_violin_mode(config)
        exit(0)

    N_NEURONS = config["simulation"]["n_neurons"]
    SIM_TIME = config["simulation"]["sim_time"]
    DT = config["simulation"]["dt"]
    N_TIMESTEPS = int(SIM_TIME / DT)

    W_IN_SCALE = config["reservoir"]["W_in_scale"]

    USE_TIME_DELAY = config["tdrc"]["use_time_delay"]
    N_LAGS = config["tdrc"]["n_lags"]
    TAU_MS = config["tdrc"]["tau_ms"]
    LAG_MODE = config["tdrc"]["lag_mode"]
    RANDOM_LAG_LOW = config["tdrc"]["random_lag_low"]
    RANDOM_LAG_HIGH = config["tdrc"]["random_lag_high"]

    REGULARIZATION_ALPHA = config["training"]["regularization_alpha"]

    print("=" * 70)
    print("实验配置:")
    print(f"  N_NEURONS = {N_NEURONS}")
    print(f"  USE_TIME_DELAY = {USE_TIME_DELAY}")
    if USE_TIME_DELAY:
        print(f"  N_LAGS = {N_LAGS}")
        print(f"  TAU_MS = {TAU_MS} ms")
        print(f"  LAG_MODE = {LAG_MODE}")
        expected_D_eff = N_NEURONS * N_LAGS
        print(f"  Expected D_eff = {expected_D_eff}")
    else:
        print(f"  D_eff = {N_NEURONS} (baseline)")
    print("=" * 70)

    time_points = np.linspace(0, SIM_TIME, N_TIMESTEPS)

    train_input_signal = np.zeros(N_TIMESTEPS)
    train_input_signal[
        int(config["input_signal"]["train_pulse_start"] / DT) : int(
            config["input_signal"]["train_pulse_end"] / DT
        )
    ] = 1.0

    test_input_signal = np.zeros(N_TIMESTEPS)
    test_input_signal[
        int(config["input_signal"]["test_pulse_start"] / DT) : int(
            config["input_signal"]["test_pulse_end"] / DT
        )
    ] = 1.0

    full_input_signal = train_input_signal + test_input_signal

    freq1 = config["target_signal"]["freq1"] / 1000
    freq2 = config["target_signal"]["freq2"] / 1000
    base_target_signal = np.sin(2 * np.pi * freq1 * time_points) * np.sin(
        2 * np.pi * freq2 * time_points
    )

    print("\n运行主实验并可视化结果...")
    print("\n" + "=" * 70)
    print("运行 Baseline 实验（未开启 TDRC）...")
    print("=" * 70)

    mse_baseline, predicted_baseline, target_train, _, _ = run_and_evaluate(
        W_in_scale=W_IN_SCALE,
        n_neurons=N_NEURONS,
        sim_time=SIM_TIME,
        dt=DT,
        full_input_signal=full_input_signal,
        target_signal=base_target_signal,
        plot_results=False,
        use_time_delay=False,
        n_lags=1,
        tau_ms=TAU_MS,
        lag_mode=LAG_MODE,
        random_lag_low=RANDOM_LAG_LOW,
        random_lag_high=RANDOM_LAG_HIGH,
        regularization_alpha=REGULARIZATION_ALPHA,
        train_start_ms=config["training"]["train_start_ms"],
        train_end_ms=config["training"]["train_end_ms"],
        test_start_ms=config["training"]["test_start_ms"],
        test_duration_ms=config["training"]["test_duration_ms"],
        return_data_only=True,
    )

    print(f"  [Baseline] D_eff = {N_NEURONS}, Test MSE = {mse_baseline:.6f}")

    print("\n" + "=" * 70)
    print("运行 TDRC 实验（开启 TDRC）...")
    print("=" * 70)

    mse_tdrc, predicted_tdrc, _, _, _ = run_and_evaluate(
        W_in_scale=W_IN_SCALE,
        n_neurons=N_NEURONS,
        sim_time=SIM_TIME,
        dt=DT,
        full_input_signal=full_input_signal,
        target_signal=base_target_signal,
        plot_results=False,
        use_time_delay=True,
        n_lags=N_LAGS,
        tau_ms=TAU_MS,
        lag_mode=LAG_MODE,
        random_lag_low=RANDOM_LAG_LOW,
        random_lag_high=RANDOM_LAG_HIGH,
        regularization_alpha=REGULARIZATION_ALPHA,
        train_start_ms=config["training"]["train_start_ms"],
        train_end_ms=config["training"]["train_end_ms"],
        test_start_ms=config["training"]["test_start_ms"],
        test_duration_ms=config["training"]["test_duration_ms"],
        return_data_only=True,
    )

    print(f"  [TDRC] D_eff = {N_NEURONS * N_LAGS}, Test MSE = {mse_tdrc:.6f}")

    print("\n绘制对比图...")
    plot_comparison_results(
        time_points=time_points,
        full_input_signal=full_input_signal,
        target_output_train=target_train,
        predicted_baseline=predicted_baseline,
        predicted_tdrc=predicted_tdrc,
        dt=DT,
        n_neurons=N_NEURONS,
        n_lags=N_LAGS,
        tau_ms=TAU_MS,
        W_in_scale=W_IN_SCALE,
        mse_baseline=mse_baseline,
        mse_tdrc=mse_tdrc,
    )

    print("\n" + "=" * 70)
    print("最终结果:")
    print(f"  [Baseline] D_eff = {N_NEURONS}, Test MSE = {mse_baseline:.6f}")
    print(f"  [TDRC] D_eff = {N_NEURONS * N_LAGS}, Test MSE = {mse_tdrc:.6f}")
    print(f"  MSE 改进: {(mse_baseline - mse_tdrc) / mse_baseline * 100:.2f}%")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("如何使用:")
    print("-" * 70)
    print("1. 修改 config.yaml 文件调整实验参数")
    print("2. 运行 python main.py 查看基本实验结果")
    print("3. 运行 scans/ 文件夹中的脚本进行参数扫描:")
    print("   - python scans/scan_tau_ms.py: 扫描 TAU_MS 参数")
    print("   - python scans/scan_2d_grid.py: 2D 参数网格扫描")
    print("   - python scans/scan_saturation.py: 饱和度分析")
    print("   - python scans/scan_time_delay.py: TDRC vs 基线对比")
    print("=" * 70)
