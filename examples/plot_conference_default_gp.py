import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

# Define the kernel (covariance function)
kernel = C(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2))

# Create a Gaussian Process model
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)

# Define more fine-grained discrete points for x
x_discrete = np.linspace(-5, 5, 50).reshape(-1, 1)

# Define initial noisy training data (x_train, y_train)
np.random.seed(42)
x_train_all = np.array([[-4], [-3], [-2], [-1], [1]])
noise = 0.1 * np.random.randn(len(x_train_all))
y_train_noisy_all = np.sin(x_train_all) + noise.reshape(-1, 1)

# Plot the GP prior with discrete x
plt.figure(figsize=(12, 6))
mean_prior_discrete, sigma_prior_discrete = gp.predict(x_discrete, return_std=True)
plt.plot(x_discrete, mean_prior_discrete, 'k', lw=1, zorder=9)
plt.errorbar(x_discrete.flatten(), mean_prior_discrete.flatten(),
             yerr=2 * sigma_prior_discrete.flatten(), fmt='o', color='blue', capsize=5)
plt.title("Gaussian Process Prior with Discrete x")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)
plt.show()

# List to store figures
figures = []

for i in range(1, len(x_train_all) + 1):
    # Select subset of training data
    x_train = x_train_all[:i]
    y_train_noisy = y_train_noisy_all[:i]

    # Condition the GP on the noisy training data
    gp.fit(x_train, y_train_noisy)

    # Posterior: mean and uncertainty after conditioning on noisy data (discrete x)
    mean_post_discrete_noisy, sigma_post_discrete_noisy = gp.predict(x_discrete, return_std=True)

    # Plot the GP posterior with noisy data and discrete x
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot the mean function
    ax.plot(x_discrete, mean_post_discrete_noisy, 'k', lw=1, zorder=9)
    # Plot the uncertainty bounds as vertical bars with caps
    ax.errorbar(x_discrete.flatten(), mean_post_discrete_noisy.flatten(),
                yerr=2 * sigma_post_discrete_noisy.flatten(), fmt='o', color='blue', capsize=5)

    # Plot the noisy training data
    ax.scatter(x_train, y_train_noisy, c='r', s=50, zorder=10)  # Training data

    ax.set_title(f"Gaussian Process Posterior after Conditioning on {i} Noisy Data Points")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True)

    # Save figure to list
    figures.append(fig)

# Display all figures
for fig in figures:
    plt.show()

# Define the kernel (covariance function)
kernel = C(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2))

# Create a Gaussian Process model
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)

# Define more fine-grained discrete points for x
x_discrete = np.linspace(-5, 5, 50).reshape(-1, 1)

# Define initial noisy training data (x_train, y_train)
np.random.seed(42)
x_train_all = np.array([[-4], [-3], [-2], [-1], [1]])
noise = 0.1 * np.random.randn(len(x_train_all))
y_train_noisy_all = np.sin(x_train_all) + noise.reshape(-1, 1)

# Fit the GP model with all training data
gp.fit(x_train_all, y_train_noisy_all)

# Posterior: mean and covariance matrix after conditioning on all noisy data
mean_post_discrete_noisy, cov_post_discrete_noisy = gp.predict(x_discrete, return_cov=True)

# Plot the GP posterior with noisy data and discrete x
plt.figure(figsize=(12, 6))
plt.plot(x_discrete, mean_post_discrete_noisy, 'k', lw=1, zorder=9)
plt.errorbar(x_discrete.flatten(), mean_post_discrete_noisy.flatten(),
             yerr=2 * np.sqrt(np.diag(cov_post_discrete_noisy)), fmt='o', color='blue', capsize=5)
plt.scatter(x_train_all, y_train_noisy_all, c='r', s=50, zorder=10)  # Training data
plt.title("Gaussian Process Posterior after Conditioning on All Noisy Data Points")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)
plt.show()

# Plot the covariance matrix of the posterior
plt.figure(figsize=(8, 6))
plt.imshow(cov_post_discrete_noisy, cmap='viridis')
plt.colorbar(label='Covariance')
plt.title("Covariance Matrix of the Posterior")
plt.xlabel("x index")
plt.ylabel("x index")
plt.show()
