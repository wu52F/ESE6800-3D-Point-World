#!/usr/bin/env python3
"""Train Stage D Baseline (Single-Frame Goal-Blind UNet) and Upgraded (History+Goal Spatial Cross-Attn UNet) Diffusion Policies."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))

from experiment.diffusion_reranker import (
    ACTION_DIM,
    GOAL_TOKEN_DIM,
    HORIZON_STEPS,
    N_GOAL_TOKENS,
    N_SCENE_TOKENS,
    OBS_DIM,
    OBS_HIST_DIM,
    SCENE_TOKEN_DIM,
    ActionNormalizer,
    BatchedRobotFlowSynthesizer,
    ConditionalUNet1D,
    CosineNoiseScheduler,
    SceneObservationEncoder,
    SpatialGoalCrossAttnUNet1D,
    SpatialGoalPolicyEncoder,
    extract_h5_past_history,
    extract_h5_scene_cloud,
    extract_leakfree_goal_regions,
    extract_past_proprio_history,
    extract_policy_observation_features,
    extract_spatial_scene_goal_tokens,
)
from experiment.multichunk_advection import extract_initial_dino_features
from experiment.pointworld_adapter import load_model, model_inputs
from scripts.run_stageA_multichunk import _load_wds_test_batches, _to_cuda


def _extract_30step_h5_actions(h5_dir: Path, wds_key: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Load exact contiguous 31-frame (30-step) joints & gripper positions from source .h5."""
    if "_flows-" not in wds_key:
        return None
    ep, span = wds_key.rsplit("_flows-", 1)
    sf = int(span.split(":")[0])
    h5_path = h5_dir / f"{ep}_flows.h5"
    if not h5_path.is_file():
        return None
    c_keys = [f"{sf + 10 * m}:{sf + 10 * m + 11}" for m in range(3)]
    with h5py.File(h5_path, "r") as f:
        if not all(ck in f for ck in c_keys):
            return None
        q_parts = [f[c_keys[0]]["joint_positions"][:]]
        g_parts = [f[c_keys[0]]["gripper_positions"][:]]
        for ck in c_keys[1:]:
            q_parts.append(f[ck]["joint_positions"][1:])
            g_parts.append(f[ck]["gripper_positions"][1:])
    q_seq = np.concatenate(q_parts, axis=0).astype(np.float32)
    g_seq = np.concatenate(g_parts, axis=0).astype(np.float32)
    if q_seq.shape != (31, 7) or g_seq.shape != (31,):
        return None
    if not (np.isfinite(q_seq).all() and np.isfinite(g_seq).all()):
        return None
    return q_seq, g_seq


@torch.no_grad()
def _build_vram_dataset(
    model,
    synth: BatchedRobotFlowSynthesizer,
    batches_by_key: dict[str, dict],
    h5_dir: Path,
    excluded_eps: set[str],
) -> dict[str, torch.Tensor | list[str]]:
    obs_list, obsh_list, st_list, gt_list = [], [], [], []
    q0_list, g0_list, qseq_list, gseq_list, keys_kept = [], [], [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for wk in sorted(batches_by_key.keys()):
            ep, span = wk.rsplit("_flows-", 1)
            sf = int(span.split(":")[0])
            assert ep not in excluded_eps, f"Split leakage detected for episode {ep}"
            act = _extract_30step_h5_actions(h5_dir, wk)
            if act is None:
                continue
            q_np, g_np = act
            b = _to_cuda(batches_by_key[wk])
            Ns = b["scene_flows"].shape[2]
            in0 = model_inputs(b, torch.arange(Ns, device="cuda"))
            dino0 = extract_initial_dino_features(model, in0)
            feats = extract_policy_observation_features(b, dino0, synth)

            p0_h5_np = extract_h5_scene_cloud(h5_dir, ep, sf, frame_idx=0, voxel_m=0.012, max_points=10000)
            pg_h5_np = extract_h5_scene_cloud(
                h5_dir, ep, sf + 20, frame_idx=10, voxel_m=0.012, max_points=10000, bbox_ref=p0_h5_np, bbox_pad_m=0.10
            )
            p0_ref_t = torch.from_numpy(p0_h5_np).cuda() if p0_h5_np is not None else feats["x_w"]
            pg_t = torch.from_numpy(pg_h5_np).cuda() if pg_h5_np is not None else feats["x_w"]

            goal_reg = extract_leakfree_goal_regions(
                feats["x_w"], pg_t, feats["ee0"], p0_sensor_ref=p0_ref_t
            )
            scene_tok, goal_tok = extract_spatial_scene_goal_tokens(
                feats["x_w"], feats["raw_sf"], feats["dino_v"], pg_t, feats["ee0"],
                goal_regions=goal_reg, p0_sensor_ref=p0_ref_t,
            )
            q_hist_np, g_hist_np, _ = extract_h5_past_history(h5_dir, ep, sf, feats["q0"], feats["g0"])
            hist_vec = extract_past_proprio_history(torch.from_numpy(q_hist_np), torch.from_numpy(g_hist_np), synth)
            obs_hist_vec = torch.cat([feats["obs_vec"], hist_vec], dim=-1)

            obs_list.append(feats["obs_vec"])
            obsh_list.append(obs_hist_vec)
            st_list.append(scene_tok)
            gt_list.append(goal_tok)
            q0_list.append(feats["q0"])
            g0_list.append(feats["g0"])
            qseq_list.append(torch.from_numpy(q_np).cuda())
            gseq_list.append(torch.from_numpy(g_np).cuda())
            keys_kept.append(wk)

    return {
        "obs_vec": torch.stack(obs_list, dim=0),         # (N, 428)
        "obs_hist_vec": torch.stack(obsh_list, dim=0),   # (N, 501)
        "scene_tokens": torch.stack(st_list, dim=0),     # (N, 64, 136)
        "goal_tokens": torch.stack(gt_list, dim=0),      # (N, 64, 9)
        "q0": torch.stack(q0_list, dim=0),               # (N, 7)
        "g0": torch.stack(g0_list, dim=0),               # (N,)
        "q_seq": torch.stack(qseq_list, dim=0),          # (N, 31, 7)
        "g_seq": torch.stack(gseq_list, dim=0),          # (N, 31)
        "keys": keys_kept,
    }


@torch.no_grad()
def _evaluate_val_ddim(
    unet: torch.nn.Module,
    obs_enc: torch.nn.Module,
    sched: CosineNoiseScheduler,
    normalizer: ActionNormalizer,
    synth: BatchedRobotFlowSynthesizer,
    val_ds: dict[str, torch.Tensor],
    use_spatial_goal: bool,
    K: int = 16,
    num_steps: int = 16,
    seed: int = 42,
) -> dict[str, float]:
    unet.eval()
    obs_enc.eval()
    obs_key = "obs_hist_vec" if use_spatial_goal else "obs_vec"
    n_val = val_ds[obs_key].shape[0]
    direct_ee, best16_ee, direct_joint, spreads = [], [], [], []
    ee_gt_all = synth.compute_ee_tcp_world(val_ds["q_seq"], val_ds["g_seq"])  # (N, 31, 3)

    for i in range(n_val):
        q_k, g_k = sched.sample_candidates(
            unet,
            obs_enc,
            val_ds[obs_key][i],
            normalizer,
            val_ds["q0"][i],
            val_ds["g0"][i],
            K=K,
            num_inference_steps=num_steps,
            seed=seed + i,
            scene_tokens=val_ds["scene_tokens"][i] if use_spatial_goal else None,
            goal_tokens=val_ds["goal_tokens"][i] if use_spatial_goal else None,
        )
        ee_k = synth.compute_ee_tcp_world(q_k, g_k)
        ee_err_k = (ee_k[:, 1:] - ee_gt_all[i : i + 1, 1:]).norm(dim=-1).mean(dim=-1) * 100.0
        j_err0 = float((q_k[0, 1:] - val_ds["q_seq"][i, 1:]).norm(dim=-1).mean().item())
        direct_ee.append(float(ee_err_k[0].item()))
        best16_ee.append(float(ee_err_k.min().item()))
        direct_joint.append(j_err0)
        spreads.append(float((ee_err_k[0] - ee_err_k.min()).item()))

    return {
        "val_direct_ee_cm": float(np.mean(direct_ee)),
        "val_pool16_min_ee_cm": float(np.mean(best16_ee)),
        "val_pool_spread_cm": float(np.mean(spreads)),
        "val_direct_joint_rad": float(np.mean(direct_joint)),
    }


def _update_ema(ema_mod: torch.nn.Module, live_mod: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_live in zip(ema_mod.parameters(), live_mod.parameters()):
            p_ema.mul_(decay).add_(p_live.detach(), alpha=1.0 - decay)
        for b_ema, b_live in zip(ema_mod.buffers(), live_mod.buffers()):
            b_ema.copy_(b_live)


def _train_policy_variant(
    variant_name: str,
    use_spatial_goal: bool,
    train_ds: dict[str, torch.Tensor],
    val_ds: dict[str, torch.Tensor],
    normalizer: ActionNormalizer,
    x0_train: torch.Tensor,
    x0_val: torch.Tensor,
    synth: BatchedRobotFlowSynthesizer,
    sup_cfg: dict,
    ckpt_out: Path,
    seed: int,
) -> dict:
    """Shared VRAM-resident BF16 + EMA training harness for both Baseline A and Upgraded Policy B."""
    obs_key = "obs_hist_vec" if use_spatial_goal else "obs_vec"
    obs_dim = OBS_HIST_DIM if use_spatial_goal else OBS_DIM
    if use_spatial_goal:
        obs_enc: torch.nn.Module = SpatialGoalPolicyEncoder(obs_dim, 256).cuda()
        unet: torch.nn.Module = SpatialGoalCrossAttnUNet1D(ACTION_DIM, 256, down_dims=(128, 256, 384)).cuda()
    else:
        obs_enc = SceneObservationEncoder(obs_dim, 256).cuda()
        unet = ConditionalUNet1D(ACTION_DIM, 256, down_dims=(128, 256, 384)).cuda()
    obs_enc.fit_norm(train_ds[obs_key])

    ema_obs_enc = deepcopy(obs_enc).eval()
    ema_unet = deepcopy(unet).eval()
    for p in list(ema_obs_enc.parameters()) + list(ema_unet.parameters()):
        p.requires_grad_(False)

    n_diff_steps = int(sup_cfg["train_diffusion_steps"])
    ddim_steps = int(sup_cfg["ddim_inference_steps"])
    k_cand = int(sup_cfg["num_candidates_K"])
    epochs = int(sup_cfg["epochs"])
    lr = float(sup_cfg["lr"])
    sched = CosineNoiseScheduler(n_diff_steps)

    n_train = train_ds[obs_key].shape[0]
    n_val = val_ds[obs_key].shape[0]
    noise_fanout = 8
    steps_per_epoch = 12
    total_steps = epochs * steps_per_epoch

    params = list(obs_enc.parameters()) + list(unet.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=2e-4)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    torch.cuda.reset_peak_memory_stats()
    t0_wall = time.perf_counter()
    samples_processed = 0
    history = []
    best_score = float("inf")
    best_payload = None

    obs_all = train_ds[obs_key].unsqueeze(0).expand(noise_fanout, n_train, obs_dim).reshape(-1, obs_dim)
    x0_all = x0_train.unsqueeze(0).expand(noise_fanout, n_train, HORIZON_STEPS, ACTION_DIM).reshape(-1, HORIZON_STEPS, ACTION_DIM)
    if use_spatial_goal:
        st_all = train_ds["scene_tokens"].unsqueeze(0).expand(noise_fanout, n_train, N_SCENE_TOKENS, SCENE_TOKEN_DIM).reshape(-1, N_SCENE_TOKENS, SCENE_TOKEN_DIM)
        gt_all = train_ds["goal_tokens"].unsqueeze(0).expand(noise_fanout, n_train, N_GOAL_TOKENS, GOAL_TOKEN_DIM).reshape(-1, N_GOAL_TOKENS, GOAL_TOKEN_DIM)
    b_eff = obs_all.shape[0]

    for epoch in range(1, epochs + 1):
        obs_enc.train()
        unet.train()
        ep_losses = []
        for _ in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            t_rand = torch.randint(0, n_diff_steps, (b_eff,), device="cuda", dtype=torch.long)
            noise = torch.randn_like(x0_all)
            xt = sched.add_noise(x0_all, noise, t_rand)
            keep_mask = torch.rand((b_eff,), device="cuda") >= 0.15
            obs_noisy = obs_all + 0.02 * torch.randn_like(obs_all) * obs_enc.obs_std

            with torch.autocast("cuda", dtype=torch.bfloat16):
                if use_spatial_goal:
                    st_noisy = st_all.clone()
                    st_noisy[..., :4] = st_noisy[..., :4] + 0.008 * torch.randn_like(st_noisy[..., :4])
                    gt_noisy = gt_all.clone()
                    gt_noisy[..., :7] = gt_noisy[..., :7] + 0.008 * torch.randn_like(gt_noisy[..., :7])
                    cond = obs_enc(obs_noisy, keep_mask=keep_mask, scene_tokens=st_noisy, goal_tokens=gt_noisy)
                else:
                    cond = obs_enc(obs_noisy, keep_mask=keep_mask)
                eps_pred = unet(xt, t_rand, cond)
                loss_eps = F.mse_loss(eps_pred.float(), noise)
                x0_hat = sched.predict_x0_from_eps(xt, t_rand, eps_pred.float())
                w_low_t = (t_rand < n_diff_steps // 2).float().view(-1, 1, 1)
                vel_gt = x0_all[:, 1:] - x0_all[:, :-1]
                vel_hat = x0_hat[:, 1:] - x0_hat[:, :-1]
                loss_vel = (w_low_t * F.smooth_l1_loss(vel_hat, vel_gt, beta=0.1, reduction="none")).mean()
                loss = loss_eps + 0.15 * loss_vel

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            lr_sched.step()
            _update_ema(ema_obs_enc, obs_enc, decay=0.995)
            _update_ema(ema_unet, unet, decay=0.995)

            ep_losses.append(float(loss.detach().item()))
            samples_processed += b_eff

        ema_obs_enc.eval()
        ema_unet.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            val_loss_acc = 0.0
            gen_v = torch.Generator(device="cuda").manual_seed(1000 + epoch)
            for t_fixed in (10, 35, 65, 90):
                tv = torch.full((n_val,), t_fixed, device="cuda", dtype=torch.long)
                nv = torch.randn(x0_val.shape, generator=gen_v, device="cuda", dtype=torch.float32)
                xtv = sched.add_noise(x0_val, nv, tv)
                if use_spatial_goal:
                    cv = ema_obs_enc(
                        val_ds[obs_key],
                        keep_mask=torch.ones(n_val, dtype=torch.bool, device="cuda"),
                        scene_tokens=val_ds["scene_tokens"],
                        goal_tokens=val_ds["goal_tokens"],
                    )
                else:
                    cv = ema_obs_enc(val_ds[obs_key], keep_mask=torch.ones(n_val, dtype=torch.bool, device="cuda"))
                ev = ema_unet(xtv, tv, cv)
                val_loss_acc += float(F.mse_loss(ev.float(), nv).item()) / 4.0

        row_log = {"epoch": epoch, "train_loss": float(np.mean(ep_losses)), "val_eps_mse": val_loss_acc}
        if epoch == 1 or (epoch % 5 == 0) or epoch == epochs:
            val_m = _evaluate_val_ddim(
                ema_unet, ema_obs_enc, sched, normalizer, synth, val_ds,
                use_spatial_goal=use_spatial_goal, K=k_cand, num_steps=ddim_steps, seed=seed,
            )
            row_log.update(val_m)
            score = val_m["val_direct_ee_cm"]
            if score < best_score:
                best_score = score
                best_payload = {
                    "schema_version": 2,
                    "variant": variant_name,
                    "use_spatial_goal": bool(use_spatial_goal),
                    "seed": seed,
                    "epoch": epoch,
                    "best_val_direct_ee_cm": best_score,
                    "val_metrics": val_m,
                    "obs_dim": obs_dim,
                    "action_dim": ACTION_DIM,
                    "horizon_steps": HORIZON_STEPS,
                    "train_diffusion_steps": n_diff_steps,
                    "ddim_inference_steps": ddim_steps,
                    "num_params": sum(p.numel() for p in params),
                    "normalizer": normalizer.state_dict(),
                    "obs_encoder_state": {k: v.detach().cpu() for k, v in ema_obs_enc.state_dict().items()},
                    "unet_state": {k: v.detach().cpu() for k, v in ema_unet.state_dict().items()},
                }
            print(
                f"[{variant_name}] ep {epoch:02d}/{epochs} | tr={row_log['train_loss']:.4f} | val_mse={val_loss_acc:.4f} "
                f"| Direct EE={val_m['val_direct_ee_cm']:.2f} cm | Pool16 Min={val_m['val_pool16_min_ee_cm']:.2f} cm "
                f"(spread={val_m['val_pool_spread_cm']:.2f} cm)",
                flush=True,
            )
        history.append(row_log)

    elapsed_s = time.perf_counter() - t0_wall
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024**3))
    assert best_payload is not None
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_payload, ckpt_out)
    return {
        "variant": variant_name,
        "checkpoint": str(ckpt_out.relative_to(ROOT)),
        "use_spatial_goal": bool(use_spatial_goal),
        "n_train": n_train,
        "n_val": n_val,
        "num_params": best_payload["num_params"],
        "effective_batch_size": b_eff,
        "epochs": epochs,
        "optimizer_steps": total_steps,
        "elapsed_sec": elapsed_s,
        "throughput_samples_per_sec": float(samples_processed / max(elapsed_s, 1e-6)),
        "peak_vram_gb": peak_vram_gb,
        "best_epoch": best_payload["epoch"],
        "best_val_metrics": best_payload["val_metrics"],
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stageD_reranker.json")
    parser.add_argument("--force", action="store_true")
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config if not cli.config.is_absolute() else cli.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    base_ckpt_out = ROOT / cfg["baseline_policy_checkpoint_out"]
    spatial_ckpt_out = ROOT / cfg["policy_checkpoint_out"]
    summary_path = ROOT / "results/stageD/train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if base_ckpt_out.is_file() and spatial_ckpt_out.is_file() and not cli.force:
        print("Both Stage D policy checkpoints exist; pass --force to retrain.", flush=True)
        return 0

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    excluded_eps = {
        r["episode_id"]
        for r in (splits["multichunk_dev_chains"] + splits["multichunk_eval_chains"])
    }
    h5_dir = ROOT / "data/phase2/raw/restored/droid/flows-fs-optimized"
    urdf_path = ROOT / "PointWorld/assets/franka_description/franka_panda_robotiq_2f85.urdf"

    os.chdir(ROOT / "PointWorld")
    pw_model, pw_args, _ = load_model(ROOT)
    pw_model.eval()
    synth = BatchedRobotFlowSynthesizer(str(urdf_path), device="cuda")

    train_man = json.loads((ROOT / "data/phase2/manifests/multichunk_pure_train_wds_manifest.json").read_text(encoding="utf-8"))
    val_man = json.loads((ROOT / "data/phase2/manifests/multichunk_pure_val_wds_manifest.json").read_text(encoding="utf-8"))
    print("Loading pure_train & pure_val WDS shards for Stage D Diffusion Policies ...", flush=True)
    train_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_pure_train", len(train_man["test_clip_keys"]), pw_model, pw_args)
    val_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_pure_val", len(val_man["test_clip_keys"]), pw_model, pw_args)

    print("Extracting t=0 DINOv3+3D observations, 6-frame history, leak-free goal tokens, and 30-step H5 actions ...", flush=True)
    train_ds = _build_vram_dataset(pw_model, synth, train_batches, h5_dir, excluded_eps)
    val_ds = _build_vram_dataset(pw_model, synth, val_batches, h5_dir, excluded_eps)
    del pw_model, train_batches, val_batches
    torch.cuda.empty_cache()

    print(f"VRAM-resident Stage D datasets ready: N_train={train_ds['obs_vec'].shape[0]}, N_val={val_ds['obs_vec'].shape[0]}", flush=True)
    normalizer = ActionNormalizer().fit(train_ds["q_seq"], train_ds["g_seq"])
    x0_train = normalizer.encode(train_ds["q_seq"], train_ds["g_seq"])
    x0_val = normalizer.encode(val_ds["q_seq"], val_ds["g_seq"])
    sup_cfg = cfg["action_supplier"]

    base_res = _train_policy_variant(
        "single_frame_goal_blind", False, train_ds, val_ds, normalizer, x0_train, x0_val,
        synth, sup_cfg, base_ckpt_out, seed=seed,
    )
    spatial_res = _train_policy_variant(
        "spatial_goal_history_xattn", True, train_ds, val_ds, normalizer, x0_train, x0_val,
        synth, sup_cfg, spatial_ckpt_out, seed=seed,
    )

    summary = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "n_train": int(train_ds["obs_vec"].shape[0]),
        "n_val": int(val_ds["obs_vec"].shape[0]),
        "num_params": spatial_res["num_params"],
        "effective_batch_size": spatial_res["effective_batch_size"],
        "epochs": spatial_res["epochs"],
        "elapsed_sec": spatial_res["elapsed_sec"],
        "throughput_samples_per_sec": spatial_res["throughput_samples_per_sec"],
        "peak_vram_gb": max(base_res["peak_vram_gb"], spatial_res["peak_vram_gb"]),
        "best_epoch": spatial_res["best_epoch"],
        "best_val_metrics": spatial_res["best_val_metrics"],
        "baseline_single_frame": {k: v for k, v in base_res.items() if k != "history"},
        "spatial_goal_history": {k: v for k, v in spatial_res.items() if k != "history"},
        "history": spatial_res["history"],
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Stage D v2 training complete -> Baseline val Direct EE={base_res['best_val_metrics']['val_direct_ee_cm']:.2f} cm | "
        f"History+Goal XAttn val Direct EE={spatial_res['best_val_metrics']['val_direct_ee_cm']:.2f} cm",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
