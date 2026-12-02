"""Block Gauss-Newton with differentiable linear solves."""

from dataclasses import replace

import torch

from ..geometry.graph import apply_node_increments
from ..geometry.lie import retract_pose
from .factors import depth_system, frame_system, objective


def limit_vector(vector, maximum):
    scale = (maximum / vector.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1)
    return vector * scale


class GeometricSolver:
    def __init__(self, config):
        self.config = config

    def _accept(self, state, proposal, obs, graph, static_only):
        if not self.config.backtracking:
            return proposal(1.0)
        before = objective(obs, graph, state, self.config, static_only).detach()
        for scale in (1.0, 0.5, 0.25, 0.125):
            candidate = proposal(scale)
            after = objective(obs, graph, candidate, self.config, static_only).detach()
            if torch.isfinite(after) and after <= before + 1e-6:
                return candidate
        return state

    def step(self, obs, graph, state, static_only=False):
        cfg = self.config
        residual, jacobian = frame_system(obs, graph, state, cfg, static_only)
        if static_only:
            jacobian = jacobian[..., :6]
        j = jacobian[1:]
        r = residual[1:]
        hessian = j.transpose(-1, -2) @ j
        diagonal = hessian.diagonal(dim1=-2, dim2=-1).clamp_min(1)
        hessian = hessian + cfg.damping * torch.diag_embed(diagonal)
        gradient = (j.transpose(-1, -2) @ r[..., None]).squeeze(-1)
        step = torch.linalg.solve(hessian, -gradient)
        step = torch.cat((torch.zeros_like(step[:1]), step), 0)
        camera_step = torch.cat(
            (
                limit_vector(step[:, :3], cfg.max_rotation_step),
                limit_vector(step[:, 3:6], cfg.max_translation_step),
            ),
            -1,
        )
        if static_only:
            node_step = torch.zeros_like(graph.increments)
        else:
            node_step = step[:, 6:].reshape_as(graph.increments)
            node_step = torch.cat(
                (
                    limit_vector(node_step[..., :3], cfg.max_rotation_step),
                    limit_vector(node_step[..., 3:], cfg.max_translation_step),
                ),
                -1,
            )

        def frame_proposal(scale):
            candidate = apply_node_increments(state, node_step * scale)
            return replace(candidate, poses=retract_pose(state.poses, camera_step * scale))

        state = self._accept(state, frame_proposal, obs, graph, static_only)
        gradient, hessian = depth_system(obs, graph, state, cfg, static_only)
        depth_step = (-gradient / (hessian + cfg.damping * hessian.clamp_min(1))).clamp(
            -cfg.max_depth_step, cfg.max_depth_step
        )
        if static_only:
            depth_step = depth_step * (graph.assignments[:, 0] > 0.5)
        # The first reference depth fixes the remaining scale freedom.
        depth_step = torch.cat((torch.zeros_like(depth_step[:1]), depth_step[1:]))
        state = self._accept(
            state,
            lambda scale: replace(state, log_depth=state.log_depth + scale * depth_step),
            obs,
            graph,
            static_only,
        )
        return state

    def __call__(self, obs, graph, state, static_only=False):
        history = [float(objective(obs, graph, state, self.config, static_only).detach())]
        for _ in range(self.config.iterations):
            state = self.step(obs, graph, state, static_only)
            history.append(float(objective(obs, graph, state, self.config, static_only).detach()))
        return state, history
