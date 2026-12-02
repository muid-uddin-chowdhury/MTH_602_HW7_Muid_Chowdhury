"""MTH 602 HW7, Part 2.  Usage:  python run_my_model.py q0 p0 T_final
Prints q(T_final) and p(T_final) from the trained neural Hamiltonian."""
import os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")   # CPU only
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))

def load_params(path):
    data = np.load(path)
    n_layers = len(data["hidden"]) + 1
    layers = [{"W": jnp.asarray(data[f"W{i}"]), "b": jnp.asarray(data[f"b{i}"])} for i in range(n_layers)]
    return {"mlp": layers, "quad": jnp.asarray(data["quad"])}

def hamiltonian(params, z):
    h = z
    for layer in params["mlp"][:-1]:
        h = jnp.tanh(h @ layer["W"] + layer["b"])
    H = (h @ params["mlp"][-1]["W"] + params["mlp"][-1]["b"])[0]
    a, b, c = params["quad"]
    return H + 0.5 * (a * z[0] ** 2 + 2.0 * b * z[0] * z[1] + c * z[1] ** 2)

def vector_field(params, z):
    dH = jax.grad(hamiltonian, argnums=1)(params, z)
    return jnp.array([dH[1], -dH[0]])

def rk4_step(params, z, dt):
    f = lambda y: vector_field(params, y)
    k1 = f(z); k2 = f(z + 0.5 * dt * k1); k3 = f(z + 0.5 * dt * k2); k4 = f(z + dt * k3)
    return z + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

@jax.jit
def final_state(params, z0, dt, n):
    return jax.lax.fori_loop(0, n, lambda i, z: rk4_step(params, z, dt), z0)

def main():
    if len(sys.argv) != 4:
        sys.stderr.write("usage: python run_my_model.py q0 p0 T_final\n"); sys.exit(1)
    q0, p0, T = (float(x) for x in sys.argv[1:])
    if T < 0:
        sys.stderr.write("T_final must be >= 0\n"); sys.exit(1)
    params = load_params(os.path.join(HERE, "model_params.npz"))
    z = jnp.array([q0, p0], dtype=jnp.float64)
    if T > 0:
        n = int(np.ceil(T / 0.01))          # RK4 step size <= 0.01
        z = final_state(params, z, T / n, n)
    print(f"{float(z[0]):.12g} {float(z[1]):.12g}")

if __name__ == "__main__":
    main()
