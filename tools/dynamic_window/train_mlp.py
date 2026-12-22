import argparse
import csv
from pathlib import Path
import numpy as np
import yaml


def sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def silu_forward(z):
    s = sigmoid(z)
    return z * s, s


def silu_backward(grad_out, z, s):
    # d(z * s)/dz = s + z * s * (1 - s)
    return grad_out * (s + z * s * (1.0 - s))


class Adam:
    def __init__(self, params, lr=1e-3, wd=1e-5):
        self.params = params
        self.lr = lr
        self.wd = wd
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads, lr=None):
        self.t += 1
        cur_lr = self.lr if lr is None else lr
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if self.wd > 0.0 and p.ndim == 2:
                g = g + self.wd * p
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)
            m_hat = self.m[i] / (1.0 - b1 ** self.t)
            v_hat = self.v[i] / (1.0 - b2 ** self.t)
            p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)


class MLP:
    def __init__(self, dims, rng, out_sigmoid=False):
        self.dims = dims
        self.out_sigmoid = out_sigmoid
        self.weights = []
        self.biases = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            scale = np.sqrt(2.0 / d_in)
            self.weights.append(rng.normal(0.0, scale, size=(d_out, d_in)).astype(np.float64))
            self.biases.append(np.zeros(d_out, dtype=np.float64))

    def params(self):
        out = []
        for w, b in zip(self.weights, self.biases):
            out.append(w)
            out.append(b)
        return out

    def forward(self, x):
        h = x
        cache = []
        n_layers = len(self.weights)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ w.T + b
            if i < n_layers - 1:
                h_next, s = silu_forward(z)
                cache.append((h, z, s))
                h = h_next
            else:
                if self.out_sigmoid:
                    s = sigmoid(z)
                    cache.append((h, z, s))
                    h = s
                else:
                    cache.append((h, z, None))
                    h = z
        return h, cache

    def backward(self, grad_out, cache):
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)
        g = grad_out
        n_layers = len(self.weights)
        for i in reversed(range(n_layers)):
            h_prev, z, s = cache[i]
            if i == n_layers - 1:
                if self.out_sigmoid:
                    g = g * s * (1.0 - s)
            else:
                g = silu_backward(g, z, s)
            grads_w[i] = g.T @ h_prev
            grads_b[i] = np.sum(g, axis=0)
            g = g @ self.weights[i]
        grads = []
        for gw, gb in zip(grads_w, grads_b):
            grads.append(gw)
            grads.append(gb)
        return grads, g


def load_dataset(path: Path):
    rows = []
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for r in reader:
            if len(r) != 17:
                raise ValueError(f"第 {reader.line_num} 行列数错误")
            rows.append([float(v) for v in r])
    data = np.asarray(rows, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] < 100 or not np.isfinite(data).all():
        raise ValueError(f"Dataset too small: {data.shape}")
    X = data[:, :13]
    U = data[:, 13:16]
    Y = data[:, 16:17]
    return header, X, U, Y


def huber_loss_and_grad(pred, target, delta=0.05):
    err = pred - target
    abs_err = np.abs(err)
    quad = np.minimum(abs_err, delta)
    lin = abs_err - quad
    loss = np.mean(0.5 * quad * quad + delta * lin)
    grad = np.where(abs_err <= delta, err, delta * np.sign(err)) / len(pred)
    return float(loss), grad


class CriticFeatures:
    # 角速度、视线角速度、摆幅、角速度峰值、角加速度峰值与动作的交互。
    columns = [4, 5, 7, 8, 9]

    def __init__(self, x, u):
        raw = self.raw(x, u)
        self.mean = raw.mean(axis=0)
        self.std = np.maximum(raw.std(axis=0), 1e-6)

    def raw(self, x, u):
        cross = x[:, self.columns, None] * (u[:, None, :] - 0.5)
        return np.hstack([x, u, cross.reshape(len(x), -1)])

    def encode(self, x, u):
        return (self.raw(x, u) - self.mean) / self.std

    def action_gradient(self, x, gradient):
        g = gradient / self.std
        cross = g[:, 16:].reshape(len(x), len(self.columns), 3)
        return g[:, 13:16] + np.sum(cross * x[:, self.columns, None], axis=1)


def main():
    parser = argparse.ArgumentParser(description="Train 17mm dynamic window MLP via surrogate distillation")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--critic-epochs", type=int, default=140)
    parser.add_argument("--actor-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--smooth-weight", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    _, X, U, Y = load_dataset(args.dataset)
    print(f"Loaded dataset: N={len(X)}, score min={Y.min():.4f}, median={np.median(Y):.4f}, max={Y.max():.4f}")

    # 同一场景的所有候选必须属于同一分区。
    states, groups = np.unique(X, axis=0, return_inverse=True)
    if len(states) < 2:
        raise ValueError("至少需要两个独立场景")
    groups = groups.ravel()
    val_groups = rng.permutation(len(states))[:max(1, round(0.15 * len(states)))]
    val_idx = np.isin(groups, val_groups)
    tr_idx = ~val_idx
    x_min = X[tr_idx].min(axis=0)
    x_max = X[tr_idx].max(axis=0)
    x_mean = X[tr_idx].mean(axis=0)
    x_std = X[tr_idx].std(axis=0)
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    Xn = (X - x_mean) / x_std

    features = CriticFeatures(Xn[tr_idx], U[tr_idx])
    XU_tr = features.encode(Xn[tr_idx], U[tr_idx])
    Y_tr = Y[tr_idx]
    XU_va = features.encode(Xn[val_idx], U[val_idx])
    Y_va = Y[val_idx]

    critic = MLP([XU_tr.shape[1], 128, 128, 64, 1], rng, out_sigmoid=False)
    opt_c = Adam(critic.params(), lr=3e-3, wd=1e-5)

    best_r2 = -1e9
    best_critic_state = None
    for epoch in range(1, args.critic_epochs + 1):
        perm = rng.permutation(len(XU_tr))
        lr = 3e-3 * 0.5 * (1.0 + np.cos(np.pi * epoch / args.critic_epochs))
        for start in range(0, len(XU_tr), args.batch_size):
            b = perm[start:start + args.batch_size]
            pred, cache = critic.forward(XU_tr[b])
            _, g = huber_loss_and_grad(pred, Y_tr[b], delta=0.04)
            grads, _ = critic.backward(g, cache)
            opt_c.step(grads, lr=max(lr, 1e-4))

        if epoch % 10 == 0 or epoch == args.critic_epochs:
            va_pred, _ = critic.forward(XU_va)
            mse = float(np.mean((va_pred - Y_va) ** 2))
            var = float(np.var(Y_va))
            r2 = 1.0 - mse / max(var, 1e-12)
            if r2 > best_r2:
                best_r2 = r2
                best_critic_state = ([w.copy() for w in critic.weights], [b.copy() for b in critic.biases])
            print(f"[Critic] epoch {epoch:3d}/{args.critic_epochs} val_rmse={np.sqrt(mse):.5f} val_R2={r2:.4f}")

    if best_critic_state is not None:
        critic.weights, critic.biases = best_critic_state
    print(f"[Critic] best val R2 = {best_r2:.4f}")

    X_states = np.unique(Xn[tr_idx], axis=0)
    print(f"[Actor] unique scenario states = {len(X_states)}")

    actor = MLP([13, 64, 64, 3], rng, out_sigmoid=True)
    opt_a = Adam(actor.params(), lr=3e-3, wd=1e-5)

    for epoch in range(1, args.actor_epochs + 1):
        perm = rng.permutation(len(X_states))
        lr = 3e-3 * 0.5 * (1.0 + np.cos(np.pi * epoch / args.actor_epochs))
        bs = min(args.batch_size, max(32, len(X_states) // 4))
        for start in range(0, len(X_states), bs):
            xb = X_states[perm[start:start + bs]]
            u_pred, a_cache = actor.forward(xb)
            xu = features.encode(xb, u_pred)
            j_pred, c_cache = critic.forward(xu)
            g_j = -np.ones_like(j_pred) / len(xb)
            _, g_xu = critic.backward(g_j, c_cache)
            g_u = features.action_gradient(xb, g_xu)

            # 对扰动前后的两条计算路径同时求导。
            if args.smooth_weight > 0.0:
                eps = rng.normal(0.0, 0.05, size=xb.shape)
                u_pert, pert_cache = actor.forward(xb + eps)
                diff = 2.0 * args.smooth_weight * (u_pred - u_pert) / len(xb)
                pert_grads, _ = actor.backward(-diff, pert_cache)
                a_grads, _ = actor.backward(g_u + diff, a_cache)
                a_grads = [a + b for a, b in zip(a_grads, pert_grads)]
            else:
                a_grads, _ = actor.backward(g_u, a_cache)
            opt_a.step(a_grads, lr=max(lr, 1e-4))

        if epoch % 20 == 0 or epoch == args.actor_epochs:
            u_all, _ = actor.forward(X_states)
            j_all, _ = critic.forward(features.encode(X_states, u_all))
            print(
                f"[Actor]  epoch {epoch:3d}/{args.actor_epochs} "
                f"mean_pred_score={float(np.mean(j_all)):.4f} "
                f"u0_mean={float(np.mean(u_all[:,0])):.3f} "
                f"u1_mean={float(np.mean(u_all[:,1])):.3f} "
                f"u2_mean={float(np.mean(u_all[:,2])):.3f}"
            )

    payload = {
        "metadata": {
            "architecture": "13->64->64->3 (SiLU + Sigmoid)",
            "dataset_rows": int(len(X)),
            "unique_scenarios": int(len(states)),
            "validation_scenarios": int(len(val_groups)),
            "smooth_weight": args.smooth_weight,
            "critic_val_r2": float(best_r2),
        },
        "input_mean": x_mean.tolist(),
        "input_std": x_std.tolist(),
        "input_min": x_min.tolist(),
        "input_max": x_max.tolist(),
        "w1": actor.weights[0].tolist(),
        "b1": actor.biases[0].tolist(),
        "w2": actor.weights[1].tolist(),
        "b2": actor.biases[1].tolist(),
        "w3": actor.weights[2].tolist(),
        "b3": actor.biases[2].tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    print(f"Exported MLP weights to {args.output}")


if __name__ == "__main__":
    main()
