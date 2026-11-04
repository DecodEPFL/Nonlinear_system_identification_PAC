import torch, os
import numpy as np
import seaborn as sns
from datetime import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.stats import multivariate_normal # TODO: use something compatible with tensors


def plot_output_data(y_data, save_folder, OL_or_CL):
    # Create figure
    plt.figure(figsize=(6, 6))

    # Plot each batch for real plant with a color gradient
    scatter1 = None
    for i in range(min(20, y_data.shape[0])):  # Iterate over batches
        num_points = len(y_data[i, :, 0])
        colors = np.linspace(0, 100, num_points)  # Scale colors from 0 to 100
        scatter1 = plt.scatter(y_data[i, :, 0], y_data[i, :, 1], c=colors, cmap="plasma", s=5)  # Real plant trajectories
        # Plot initial conditions as red "x"
        # plt.scatter(robot1_x[0], robot1_y[0], c="red", marker="x", s=50, label="Initial conditions")


    # Formatting
    plt.xlabel("X position", fontsize=14)  # Increase font size for x-label
    plt.ylabel("Y position", fontsize=14)  # Increase font size for y-label
    plt.grid(True)


    # Adjust tick label size
    plt.xticks(fontsize=12)  # Increase font size for x-axis ticks
    plt.yticks(fontsize=12)  # Increase font size for y-axis ticks

    # Add colorbars for both datasets
    cbar1 = plt.colorbar(scatter1)
    cbar1.set_label("Time", fontsize=14)  # Increase font size for colorbar label
    cbar1.set_ticks(np.linspace(0, 100, 5))  # Set ticks from 0 to 100

    # Save the plot
    plot_path = os.path.join(save_folder, f"2D_{OL_or_CL}true.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def plot_OL_comparison(y_OL_test,y_OL_1,y_OL_2,y_OL_3,y_OL_4, save_folder):
    # -------------------------plot open loop simulation of the real plant and the identified model S in closed loop with K----------------------------------------------------

    # Create a figure with three subplots
    fig, axes = plt.subplots(5, 1, figsize=(10, 8), sharex=True)

    # Plot Plant Outputs
    axes[0].plot(y_OL_test[:, :, 1].T, alpha=0.6)
    axes[0].set_title("Real system")
    axes[0].set_xlabel("Time Step")
    axes[0].set_ylabel("System Output")
    axes[0].grid(True)

    # Plot Plant Outputs
    axes[1].plot(y_OL_1[:, :, 1].T, alpha=0.6)
    axes[1].set_title("Strategy 1")
    axes[1].set_xlabel("Time Step")
    axes[1].set_ylabel("System Output")
    axes[1].grid(True)

    # Plot Plant Outputs
    axes[2].plot(y_OL_2[:, :, 1].T, alpha=0.6)
    axes[2].set_title("Strategy 2")
    axes[2].set_xlabel("Time Step")
    axes[2].set_ylabel("System Output")
    axes[2].grid(True)

    # Plot Plant Outputs
    axes[3].plot(y_OL_3[:, :, 1].T, alpha=0.6)
    axes[3].set_title("Strategy 3")
    axes[3].set_xlabel("Time Step")
    axes[3].set_ylabel("System Output")
    axes[3].grid(True)

    # Plot Plant Outputs
    axes[4].plot(y_OL_4[:, :, 1].T, alpha=0.6)
    axes[4].set_title("Strategy 4")
    axes[4].set_xlabel("Time Step")
    axes[4].set_ylabel("System Output")
    axes[4].grid(True)

    fig.suptitle("Open Loop Trajectories of the True Plant and the identified models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plot_path = os.path.join(save_folder, "comparison_OL.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def plot_shaded_OL_comparison(y_OL_test_np,y_OL_1,y_OL_2,y_OL_3, save_folder):
    clrs = sns.color_palette("husl", 4)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot for y_CL (Real Plant Outputs)
    mean_OL = np.mean(y_OL_test_np, axis=0)  # Mean trajectory
    std_OL = np.std(y_OL_test_np, axis=0)    # Standard deviation
    epochs = list(range(horizon))

    ax.plot(epochs, mean_OL[:, 0], label="Real system", c=clrs[0], lw=2)
    ax.fill_between(epochs, mean_OL[:, 0] - std_OL[:, 0], mean_OL[:, 0] + std_OL[:, 0],
                    color=clrs[0], alpha=0.3)

    # Plot for y_CL_G (Identified Model Outputs)
    mean_OL_G = np.mean(y_OL_1, axis=0)  # Mean trajectory for identified model
    std_OL_G = np.std(y_OL_1, axis=0)    # Standard deviation for identified model

    ax.plot(epochs, mean_OL_G[:, 0], label="Strategy 1", c=clrs[1], lw=2)
    ax.fill_between(epochs, mean_OL_G[:, 0] - std_OL_G[:, 0], mean_OL_G[:, 0] + std_OL_G[:, 0],
                    color=clrs[1], alpha=0.3)

    # Plot for y_CL_2 (Identified Model Outputs)
    mean_OL_2 = np.mean(y_OL_2, axis=0)  # Mean trajectory for identified model
    std_OL_2 = np.std(y_OL_2, axis=0)    # Standard deviation for identified model

    ax.plot(epochs, mean_OL_2[:, 0], label="Strategy 2", c=clrs[2], lw=2)
    ax.fill_between(epochs, mean_OL_2[:, 0] - std_OL_2[:, 0], mean_OL_2[:, 0] + std_OL_2[:, 0],
                    color=clrs[2], alpha=0.3)

    # Plot for y_CL_3 (Identified Model Outputs)
    mean_OL_3 = np.mean(y_OL_3, axis=0)  # Mean trajectory for identified model
    std_OL_3 = np.std(y_OL_3, axis=0)    # Standard deviation for identified model

    ax.plot(epochs, mean_OL_3[:, 0], label="Strategy 3", c=clrs[3], lw=2)
    ax.fill_between(epochs, mean_OL_3[:, 0] - std_OL_3[:, 0], mean_OL_3[:, 0] + std_OL_3[:, 0],
                    color=clrs[3], alpha=0.3)

    # Add labels, title, and legend
    ax.set_xlabel("Time step", fontsize=12)
    ax.set_ylabel("System Output ", fontsize=12)
    ax.set_title("Real Plant and Identified Model Outputs", fontsize=14)
    ax.legend(loc='upper right')

    # Set the y-axis to logarithmic scale
    #ax.set_yscale('log')

    # Display the grid and plot
    ax.grid(True, which="both", ls="--")
    plt.tight_layout()
    plot_path = os.path.join(save_folder, "color_comparison_OL.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def plot_CL_comparison(y_CL_test,y_CL_1,y_CL_2,y_CL_3,y_CL_4, save_folder):
    # -------------------------plot closed loop simulation of the real plant and the identified model G----------------------------------------------------
    # Create a figure with three subplots
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=False)

    # Plot Plant Inputs
    axes[0].plot(y_CL_test[:, :, 0].T, alpha=0.6)
    axes[0].set_title("Real system")
    axes[0].set_xlabel("Time Step")
    axes[0].set_ylabel("System Output")
    axes[0].grid(True)

    # Plot Plant Outputs
    axes[1].plot(y_CL_1[:, :, 0].T, alpha=0.6)
    axes[1].set_title("Strategy 1")
    axes[1].set_xlabel("Time Step")
    axes[1].set_ylabel("System Output")
    axes[1].grid(True)

    # Plot Plant Outputs
    axes[2].plot(y_CL_2[:, :, 0].T, alpha=0.6)
    axes[2].set_title("Strategy 2")
    axes[2].set_xlabel("Time Step")
    axes[2].set_ylabel("System Output")
    axes[2].grid(True)

    # Plot Plant Outputs
    axes[3].plot(y_CL_3[:, :, 0].T, alpha=0.6)
    axes[3].set_title("Strategy 3")
    axes[3].set_xlabel("Time Step")
    axes[3].set_ylabel("System Output")
    axes[3].grid(True)

    fig.suptitle("Closed Loop Trajectories of the Real Plant and the identified models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plot_path = os.path.join(save_folder, "comparison_CL.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def plot_shaded_CL_comparison(y_CL_test_np,y_CL_1,y_CL_2,y_CL_3, y_CL_4, save_folder):
    clrs = sns.color_palette("husl", 5)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot for y_CL (Real Plant Outputs)
    mean_CL = np.mean(y_CL_test_np, axis=0)  # Mean trajectory
    std_CL = np.std(y_CL_test_np, axis=0)    # Standard deviation
    epochs = list(range(horizon))

    ax.plot(epochs, mean_CL[:, 0], label="Real system", c=clrs[0], lw=2)
    ax.fill_between(epochs, mean_CL[:, 0] - std_CL[:, 0], mean_CL[:, 0] + std_CL[:, 0],
                    color=clrs[0], alpha=0.3)

    # Plot for y_CL_G (Identified Model Outputs)
    mean_CL_G = np.mean(y_CL_1, axis=0)  # Mean trajectory for identified model
    std_CL_G = np.std(y_CL_1, axis=0)    # Standard deviation for identified model

    ax.plot(epochs, mean_CL_G[:, 0], label="Strategy 1", c=clrs[1], lw=2)
    ax.fill_between(epochs, mean_CL_G[:, 0] - std_CL_G[:, 0], mean_CL_G[:, 0] + std_CL_G[:, 0],
                    color=clrs[1], alpha=0.3)

    # Plot for y_CL_2 (Identified Model Outputs)
    mean_CL_2 = np.mean(y_CL_2, axis=0)  # Mean trajectory for identified model
    std_CL_2 = np.std(y_CL_2, axis=0)    # Standard deviation for identified model

    ax.plot(epochs, mean_CL_2[:, 0], label="Strategy 2", c=clrs[2], lw=2)
    ax.fill_between(epochs, mean_CL_2[:, 0] - std_CL_2[:, 0], mean_CL_2[:, 0] + std_CL_2[:, 0],
                    color=clrs[2], alpha=0.3)

    # Plot for y_CL_3 (Identified Model Outputs)
    mean_CL_3 = np.mean(y_CL_3, axis=0)  # Mean trajectory for identified model
    std_CL_3 = np.std(y_CL_3, axis=0)    # Standard deviation for identified model

    ax.plot(epochs, mean_CL_3[:, 0], label="Strategy 3", c=clrs[3], lw=2)
    ax.fill_between(epochs, mean_CL_3[:, 0] - std_CL_3[:, 0], mean_CL_3[:, 0] + std_CL_3[:, 0],
                    color=clrs[3], alpha=0.3)

    # Plot for y_CL_3 (Identified Model Outputs)
    mean_CL_4 = np.mean(y_CL_4, axis=0)  # Mean trajectory for identified model
    std_CL_4 = np.std(y_CL_4, axis=0)    # Standard deviation for identified model

    ax.plot(epochs, mean_CL_4[:, 0], label="Strategy 4", c=clrs[4], lw=2)
    ax.fill_between(epochs, mean_CL_4[:, 0] - std_CL_4[:, 0], mean_CL_4[:, 0] + std_CL_4[:, 0],
                    color=clrs[3], alpha=0.3)

    # Add labels, title, and legend
    ax.set_xlabel("Time step", fontsize=12)
    ax.set_ylabel("System Output ", fontsize=12)
    ax.set_title("Real Plant and Identified Model Outputs", fontsize=14)
    ax.legend(loc='upper right')

    # Set the y-axis to logarithmic scale
    #ax.set_yscale('log')

    # Display the grid and plot
    ax.grid(True, which="both", ls="--")
    plt.tight_layout()
    plot_path = os.path.join(save_folder, "color_comparison_CL.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def colorful_plots_comparison_1(robot1_x, robot1_y, robot2_x, robot2_y, save_folder): #strategy1
    # Create figure
    plt.figure(figsize=(8, 6))

    # Plot each batch for real plant with a color gradient
    scatter1 = None
    for i in range(20):  # Iterate over batches
        num_points = len(robot1_x[i])
        colors = np.linspace(0, 1, num_points)  # Create a gradient scale
        scatter1 = plt.scatter(robot1_x[i], robot1_y[i], c=colors, cmap="gray", s=5)  # Real plant trajectories
        # Plot initial conditions as red "x"
        plt.scatter(x0_test_np[i, 0, 0], x0_test_np[i, 0, 1], c="red", marker="x", s=50, label="Initial conditions")

    # Plot each batch for identified model with a different color gradient
    scatter2 = None
    for i in range(20):  # Iterate over batches
        num_points = len(robot2_x[i])
        colors = np.linspace(0, 1, num_points)  # Create a gradient scale
        scatter2 = plt.scatter(robot2_x[i], robot2_y[i], c=colors, cmap="plasma", s=5)  # Identified model trajectories
        # Mark initial condition with a circle
        plt.plot(robot2_x[i][0], robot2_y[i][0], 'o', color='purple', markersize=6, label='Initial (Model)' if i == 0 else "")

    # Formatting
    plt.xlabel("X position")
    plt.ylabel("Y position")
    plt.title("2D trajectories for strategy 1")
    plt.grid(True)

    # Add colorbars for both datasets
    cbar1 = plt.colorbar(scatter1, label="Time Progression (Real Plant)")
    cbar2 = plt.colorbar(scatter2, label="Time Progression (Identified Model)")

    # Save the plot
    plot_path = os.path.join(save_folder, "2D_CL_strat_1.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def colorful_plots_comparison_2(robot1_x, robot1_y, robot2_x, robot2_y, save_folder):
    # Create figure
    plt.figure(figsize=(8, 6))

    # Plot each batch for real plant with a color gradient
    scatter1 = None
    for i in range(10):  # Iterate over batches
        num_points = len(robot1_x[i])
        colors = np.linspace(0, 1, num_points)  # Create a gradient scale
        scatter1 = plt.scatter(robot1_x[i], robot1_y[i], c=colors, cmap="gray", s=5)  # Real plant trajectories
        # Plot initial conditions as red "x"
        plt.scatter(x0_test_np[i, 0, 0], x0_test_np[i, 0, 1], c="red", marker="x", s=50, label="Initial conditions")

    # Plot each batch for identified model with a different color gradient
    scatter2 = None
    for i in range(10):  # Iterate over batches
        num_points = len(robot2_x[i])
        colors = np.linspace(0, 1, num_points)  # Create a gradient scale
        scatter2 = plt.scatter(robot2_x[i], robot2_y[i], c=colors, cmap="plasma", s=5)  # Identified model trajectories
        # Mark initial condition with a circle
        plt.plot(robot2_x[i][0], robot2_y[i][0], 'o', color='purple', markersize=6,
                 label='Initial (Model)' if i == 0 else "")

    # Formatting
    plt.xlabel("X position")
    plt.ylabel("Y position")
    plt.title("2D trajectories for strategy 2")
    plt.grid(True)

    # Add colorbars for both datasets
    cbar1 = plt.colorbar(scatter1, label="Time Progression (Real Plant)")
    cbar2 = plt.colorbar(scatter2, label="Time Progression (Identified Model)")

    # Save the plot
    plot_path = os.path.join(save_folder, "2D_CL_strat_2.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def colorful_plots_comparison_3(robot1_x, robot1_y, robot2_x, robot2_y, save_folder):
    # Create figure
    plt.figure(figsize=(8, 6))

    # Plot each batch for real plant with a color gradient
    scatter1 = None
    for i in range(10):  # Iterate over batches
        num_points = len(robot1_x[i])
        colors = np.linspace(0, 1, num_points)  # Create a gradient scale
        scatter1 = plt.scatter(robot1_x[i], robot1_y[i], c=colors, cmap="gray", s=5)  # Real plant trajectories
        # Plot initial conditions as red "x"
        plt.scatter(x0_test_np[i, 0, 0], x0_test_np[i, 0, 1], c="red", marker="x", s=50, label="Initial conditions")

    # Plot each batch for identified model with a different color gradient
    scatter2 = None
    for i in range(10):  # Iterate over batches
        num_points = len(robot2_x[i])
        colors = np.linspace(0, 1, num_points)  # Create a gradient scale
        scatter2 = plt.scatter(robot2_x[i], robot2_y[i], c=colors, cmap="plasma", s=5)  # Identified model trajectories
        # Mark initial condition with a circle
        plt.plot(robot2_x[i][0], robot2_y[i][0], 'o', color='purple', markersize=6,
                 label='Initial (Model)' if i == 0 else "")

    # Formatting
    plt.xlabel("X position")
    plt.ylabel("Y position")
    plt.title("2D trajectories for strategy 3")
    plt.grid(True)

    # Add colorbars for both datasets
    cbar1 = plt.colorbar(scatter1, label="Time Progression (Real Plant)")
    cbar2 = plt.colorbar(scatter2, label="Time Progression (Identified Model)")

    # Save the plot
    plot_path = os.path.join(save_folder, "2D_CL_strat_3.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def colorful_plots_comparison_4(robot1_x, robot1_y, robot2_x, robot2_y, save_folder):
    # Create figure
    plt.figure(figsize=(8, 6))

    # Plot each batch for real plant with a color gradient
    scatter1 = None
    for i in range(10):  # Iterate over batches
        num_points = len(robot1_x[i])
        colors = np.linspace(0, 1, num_points)  # Create a gradient scale
        scatter1 = plt.scatter(robot1_x[i], robot1_y[i], c=colors, cmap="gray", s=5)  # Real plant trajectories
        # Plot initial conditions as red "x"
        plt.scatter(x0_test_np[i, 0, 0], x0_test_np[i, 0, 1], c="red", marker="x", s=50, label="Initial conditions")

    # Plot each batch for identified model with a different color gradient
    scatter2 = None
    for i in range(10):  # Iterate over batches
        num_points = len(robot2_x[i])
        colors = np.linspace(0, 1, num_points)  # Create a gradient scale
        scatter2 = plt.scatter(robot2_x[i], robot2_y[i], c=colors, cmap="plasma", s=5)  # Identified model trajectories
        # Mark initial condition with a circle
        plt.plot(robot2_x[i][0], robot2_y[i][0], 'o', color='purple', markersize=6,
                 label='Initial (Model)' if i == 0 else "")

    # Formatting
    plt.xlabel("X position")
    plt.ylabel("Y position")
    plt.title("2D trajectories for strategy 4")
    plt.grid(True)

    # Add colorbars for both datasets
    cbar1 = plt.colorbar(scatter1, label="Time Progression (Real Plant)")
    cbar2 = plt.colorbar(scatter2, label="Time Progression (Identified Model)")

    # Save the plot
    plot_path = os.path.join(save_folder, "2D_CL_strat_4.pdf")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved at: {plot_path}")
    plt.show()

def normal_plots(y_test, y_model, strategy_num='', OL_or_CL='', save_folder=None, SVGD=False, num_plots = 5, strategy_name=None):
    _name = strategy_name if strategy_name is not None else f'strategy_{strategy_num}'
    _title = _name + ('_SVGD' if SVGD else '')
    # Create figure
    plt.figure(figsize=(8, 6))
    # Plot all real plant trajectories in red
    for i in range(num_plots):
        plt.plot(y_test[i, :, 0], y_test[i, :, 1], color="red", linewidth=1.5, alpha=0.7, linestyle="--", label="Real plant" if i == 0 else "")

    # Plot all identified model trajectories in blue
    for i in range(num_plots):
        plt.plot(y_model[i, :, 0], y_model[i, :, 1], color="blue", linewidth=1.5, alpha=0.7, label="Model" if i == 0 else "")

    # Mark initial conditions
    for i in range(num_plots):
        plt.scatter(y_test[i, 0, 0], y_test[i, 0, 1], c="black", marker="x", s=40, label="Initial condition" if i == 0 else "")

    # Formatting
    plt.xlabel("X position")
    plt.ylabel("Y position")
    plt.title(f"2D {OL_or_CL} trajectories for {_title}: Real vs Identified Model")
    plt.legend()
    plt.grid(True)
    # Save the plot
    if save_folder is not None:
        plot_path = os.path.join(save_folder, f"2D_{OL_or_CL}_{_title}_simple.pdf")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.show()



def comparison_plots_empirical(y_test, y_models, save_folder, OL_or_CL):
    """
    Plot 2D trajectories for multiple models against real plant data.

    Parameters:
        y_test: np.array or tensor, shape (num_trajectories, T, 2)
        models: list of np.array or tensor, each shape (num_trajectories, T, 2)
                Length should be 4 (model_1, model_2, model_3, model_4)
        save_folder: folder to save the figure
        strategy_num: int or str for labeling
        OL_or_CL: str, "OL" or "CL" etc.
        SVGD: bool, if True adds SVGD to title
    """

    model_labels = ["Strategy 1", "Strategy 2", "Strategy 3", "Strategy 4"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for idx, ax in enumerate(axes):
        y_model = y_models[idx]
        # Plot real trajectories
        for i in range(min(20, y_test.shape[0])):
            ax.plot(
                y_test[i, :, 0], y_test[i, :, 1],
                color="red", linewidth=1.5, alpha=0.7, linestyle="--",
                label="Real plant" if i == 0 else ""
            )
        # Plot model trajectories
        for i in range(min(20, y_model.shape[0])):
            ax.plot(
                y_model[i, :, 0], y_model[i, :, 1],
                color="blue", linewidth=1.5, alpha=0.7,
                label=model_labels[idx] if i == 0 else ""
            )
        # Mark initial conditions
        for i in range(min(20, y_test.shape[0])):
            ax.scatter(
                y_test[i, 0, 0], y_test[i, 0, 1],
                c="black", marker="x", s=40,
                label="Initial condition" if i == 0 else ""
            )

        ax.set_xlabel("X position")
        ax.set_ylabel("Y position")
        ax.grid(True)
        ax.set_title(f"{model_labels[idx]}: Real vs Identified Model")
        ax.legend()

    fig.suptitle(f"2D {OL_or_CL} trajectories comparison", fontsize=18)
    plot_path = os.path.join(save_folder, f"2D_{OL_or_CL}_trajectories_comparison.pdf")

    plt.tight_layout(rect=[0, 0, 1, 0.96])  # leave space for suptitle
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.show()

def comparison_SVGD_vs_empirical(y_test, y_models, save_folder, OL_or_CL, train_or_test):
    """
    Plot 2D trajectories for two models against real plant data.

    Parameters:
        y_test: np.array or tensor, shape (num_trajectories, T, 2)
        y_models: list of np.array or tensor, length 2, each shape (num_trajectories, T, 2)
        save_folder: folder to save the figure
        strategy_num: int or str for labeling
        OL_or_CL: str, "OL" or "CL" etc.
        SVGD: bool, if True adds SVGD to title
    """

    model_labels = ["Empirical", "SVGD"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for idx, ax in enumerate(axes):
        y_model = y_models[idx]
        # Plot real trajectories
        for i in range(min(20, y_test.shape[0])):
            ax.plot(
                y_test[i, :, 0], y_test[i, :, 1],
                color="red", linewidth=1.5, alpha=0.7, linestyle="--",
                label="Real plant" if i == 0 else ""
            )
        # Plot model trajectories
        for i in range(min(20, y_model.shape[0])):
            ax.plot(
                y_model[i, :, 0], y_model[i, :, 1],
                color="blue", linewidth=1.5, alpha=0.7,
                label=model_labels[idx] if i == 0 else ""
            )
        # Mark initial conditions
        for i in range(min(20, y_test.shape[0])):
            ax.scatter(
                y_test[i, 0, 0], y_test[i, 0, 1],
                c="black", marker="x", s=40,
                label="Initial condition" if i == 0 else ""
            )

        ax.set_xlabel("X position")
        ax.set_ylabel("Y position")
        ax.grid(True)
        ax.set_title(f"{model_labels[idx]}: Real vs Identified Model")
        ax.legend()

    fig.suptitle(f"2D {OL_or_CL} trajectories empirical vs SVGD {train_or_test}", fontsize=16)
    plot_path = os.path.join(save_folder, f"2D_{OL_or_CL}_{train_or_test}_trajectories_comparison_SVGD.pdf")

    plt.tight_layout(rect=[0, 0, 1, 0.94])  # leave space for suptitle
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.show()


def save_comparison_gif(y_true, preds_dict, save_folder, filename,
                        target=None, num_robots=10, fps=15, step=5, OL_or_CL="CL"):
    """
    Animated side-by-side comparison: True plant | Strategy 1 | Strategy 2 | ...

    Parameters:
        y_true      : array (batch, T, state_dim>=2) — ground-truth trajectories
        preds_dict  : dict {label: array (batch, T, state_dim>=2)} — model predictions
        save_folder : folder to save the GIF
        filename    : output filename (e.g. "trajectories_CL.gif")
        target      : [x, y] target position; defaults to origin
        num_robots  : how many trajectories to show per panel
        fps         : frames per second
        step        : animate every `step` time-steps
        OL_or_CL   : label for the figure suptitle
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    preds_dict = {
        k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
        for k, v in preds_dict.items()
    }

    if target is None:
        target = np.array([0.0, 0.0])
    else:
        target = np.asarray(target, dtype=float)[:2]

    n = min(num_robots, y_true.shape[0])
    T = y_true.shape[1]

    all_panels = [("True plant", y_true)] + list(preds_dict.items())
    ncols = len(all_panels)

    # shared axis limits across all panels
    all_xy = np.concatenate([d[:n, :, :2] for _, d in all_panels], axis=0)
    margin = 1.0
    x_lo, x_hi = all_xy[:, :, 0].min() - margin, all_xy[:, :, 0].max() + margin
    y_lo, y_hi = all_xy[:, :, 1].min() - margin, all_xy[:, :, 1].max() + margin

    colors = plt.cm.tab20(np.linspace(0, 1, n))
    frames = list(range(0, T, step))

    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5), sharey=True)
    if ncols == 1:
        axes = [axes]

    for ax, (label, _) in zip(axes, all_panels):
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel("X [m]", fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.grid(True)
        ax.scatter(*target, marker="*", s=180, color="gold", zorder=5, label="Target")
        ax.legend(loc="upper right", fontsize=9)
    axes[0].set_ylabel("Y [m]", fontsize=11)

    # pre-build line/dot artists for each panel × robot
    trail_lines = []  # trail_lines[panel_idx][robot_idx]
    robot_dots  = []
    for ax, (_, data) in zip(axes, all_panels):
        panel_trails, panel_dots = [], []
        for i in range(n):
            line, = ax.plot([], [], "-", color=colors[i], alpha=0.35, linewidth=1)
            dot,  = ax.plot([], [], "o", color=colors[i], markersize=7, zorder=4)
            panel_trails.append(line)
            panel_dots.append(dot)
        trail_lines.append(panel_trails)
        robot_dots.append(panel_dots)

    time_txt = axes[0].text(0.02, 0.95, "", transform=axes[0].transAxes,
                            fontsize=10, verticalalignment="top")
    fig.suptitle(f"{OL_or_CL} robot trajectories — strategy comparison", fontsize=13)
    plt.tight_layout()

    all_artists = (
        [line for panel in trail_lines for line in panel]
        + [dot for panel in robot_dots for dot in panel]
        + [time_txt]
    )

    def _init():
        for a in all_artists:
            if hasattr(a, "set_data"):
                a.set_data([], [])
        time_txt.set_text("")
        return all_artists

    def _update(frame_t):
        t = min(frame_t, T - 1)
        for pidx, (_, data) in enumerate(all_panels):
            for i in range(n):
                trail_lines[pidx][i].set_data(data[i, :t+1, 0], data[i, :t+1, 1])
                robot_dots[pidx][i].set_data([data[i, t, 0]], [data[i, t, 1]])
        time_txt.set_text(f"t = {t * (1/fps):.2f} s  (step {t})")
        return all_artists

    ani = animation.FuncAnimation(
        fig, _update, frames=frames, init_func=_init, interval=1000 / fps, blit=True
    )
    gif_path = os.path.join(save_folder, filename)
    ani.save(gif_path, writer="pillow", fps=fps)
    plt.close(fig)
    print(f"GIF saved at: {gif_path}")


def save_trajectory_gif(y_trajs, save_folder, filename="robot_trajectories.gif",
                        target=None, num_robots=20, fps=15, step=5, OL_or_CL="CL"):
    """
    Animate 2D robot trajectories and save as GIF.

    Parameters:
        y_trajs: array shape (batch, T, state_dim>=2) — first two dims are x, y
        save_folder: folder to save the GIF
        filename: output filename
        target: array-like [x, y] target position; defaults to origin
        num_robots: how many trajectories to show
        fps: frames per second in the GIF
        step: animate every `step` timesteps (reduces frame count)
        OL_or_CL: label for the plot title
    """
    if isinstance(y_trajs, torch.Tensor):
        y_trajs = y_trajs.detach().cpu().numpy()

    if target is None:
        target = np.array([0.0, 0.0])
    else:
        target = np.array(target[:2])

    n = min(num_robots, y_trajs.shape[0])
    T = y_trajs.shape[1]
    xs = y_trajs[:n, :, 0]  # (n, T)
    ys = y_trajs[:n, :, 1]  # (n, T)

    # axis limits with a small margin
    margin = 1.0
    x_min, x_max = xs.min() - margin, xs.max() + margin
    y_min, y_max = ys.min() - margin, ys.max() + margin

    colors = plt.cm.tab20(np.linspace(0, 1, n))
    frames = list(range(0, T, step))

    fig, ax = plt.subplots(figsize=(6, 6))

    def draw_frame(t):
        ax.clear()
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("X position", fontsize=12)
        ax.set_ylabel("Y position", fontsize=12)
        ax.set_title(f"{OL_or_CL} robot trajectories  (t={t})", fontsize=13)
        ax.grid(True)

        # target
        ax.scatter(*target, marker="*", s=200, color="gold", zorder=5, label="Target")

        for i in range(n):
            # faded trail
            ax.plot(xs[i, :t+1], ys[i, :t+1], color=colors[i], alpha=0.35, linewidth=1)
            # current robot position
            ax.scatter(xs[i, t], ys[i, t], color=colors[i], s=40, zorder=4)

        ax.legend(loc="upper right", fontsize=10)

    ani = animation.FuncAnimation(
        fig, draw_frame, frames=frames, interval=1000 / fps
    )

    gif_path = os.path.join(save_folder, filename)
    ani.save(gif_path, writer="pillow", fps=fps)
    plt.close(fig)
    print(f"GIF saved at: {gif_path}")