"""
File 7: voi/bayesian_voi_engine.py
Implements the Two-Stage Cost-Sensitive Bayesian Value-of-Information (VOI) Decision Engine:
  - FINAL-01 (No Double-Counting in Stage A): Sets pi^(0)(d) = P(d | x) and prunes all 6 visual
    morphology questions Q_vis = {q_1, ..., q_6} at $0 cost WITHOUT multiplying P(d | x) a second time.
  - Stage B (Active Agronomic Inquiry on Q_agro = {q_7, ..., q_12}): Computes EVSI in USD/ha under
    the 10x10 USDA/ICAR loss matrix L[d, a] and halts when max_{q in Q_agro} [EVSI(q) - c(q)] <= 0.
  - AUDIT-01 (De-Circularized Holdout Simulator): Evaluates the policy (P_M) against an external
    Holdout Farmer Responder generated from P_G != P_M with a shared latent confounder Z_humid.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from config import (
    DIAGNOSTIC_QUESTIONS,
    AGRONOMIC_LOSS_MATRIX,
    POLICY_CPT_PM,
    GENERATOR_BASE_CPT_PG,
    HUMID_CONFOUNDER_SHIFT,
)


class CostSensitiveBayesianVOIEngine:
    """
    Two-Stage Bayesian Decision-Support Engine for Field Tomato Pathology.
    """
    def __init__(
        self,
        loss_matrix: np.ndarray = AGRONOMIC_LOSS_MATRIX,
        policy_cpt: np.ndarray = POLICY_CPT_PM,
        questions: List[Dict[str, object]] = DIAGNOSTIC_QUESTIONS,
        max_stage_b_questions: int = 3,
    ) -> None:
        self.loss_matrix = loss_matrix.astype(np.float64)
        self.policy_cpt = np.clip(policy_cpt, 1e-4, 1.0 - 1e-4)
        self.questions = questions
        self.max_stage_b_questions = max_stage_b_questions

        self.visual_q_indices = [i for i, q in enumerate(questions) if str(q["stage"]).startswith("A")]
        self.agro_q_indices = [i for i, q in enumerate(questions) if str(q["stage"]).startswith("B")]
        self.q_costs = np.array([float(q["cost_usd"]) for q in questions], dtype=np.float64)

    def compute_bayes_risk(self, belief: np.ndarray) -> Tuple[float, int]:
        expected_losses = belief @ self.loss_matrix
        best_action = int(np.argmin(expected_losses))
        min_risk = float(expected_losses[best_action])
        return min_risk, best_action

    def posterior_update(self, belief: np.ndarray, q_idx: int, answer: int) -> np.ndarray:
        p_one = self.policy_cpt[:, q_idx]
        likelihood = p_one if answer == 1 else (1.0 - p_one)
        unnorm = belief * likelihood
        total = float(np.sum(unnorm))
        if total <= 1e-12:
            return belief.copy()
        return unnorm / total

    def compute_evsi(self, belief: np.ndarray, q_idx: int) -> float:
        current_risk, _ = self.compute_bayes_risk(belief)
        p_one_given_d = self.policy_cpt[:, q_idx]
        p_y1 = float(np.sum(belief * p_one_given_d))
        p_y0 = 1.0 - p_y1

        post_1 = self.posterior_update(belief, q_idx, 1)
        post_0 = self.posterior_update(belief, q_idx, 0)

        risk_1, _ = self.compute_bayes_risk(post_1)
        risk_0, _ = self.compute_bayes_risk(post_0)

        expected_post_risk = p_y1 * risk_1 + p_y0 * risk_0
        return max(0.0, current_risk - expected_post_risk)

    def run_episode(
        self,
        vision_posterior: np.ndarray,
        observed_answers: np.ndarray,
        strategy: str = "cropguard_two_stage",
    ) -> Dict[str, object]:
        belief = np.clip(vision_posterior.astype(np.float64), 1e-6, 1.0)
        belief = belief / np.sum(belief)

        asked_questions: List[int] = []
        total_question_cost = 0.0

        if strategy == "vision_only":
            pass

        elif strategy == "random_inquiry":
            candidates = list(range(len(self.questions)))
            rng = np.random.default_rng(int(np.sum(vision_posterior * 10000)) % 9973)
            chosen = rng.choice(candidates, size=self.max_stage_b_questions, replace=False)
            for q_idx in chosen:
                ans = int(observed_answers[q_idx])
                belief = self.posterior_update(belief, int(q_idx), ans)
                asked_questions.append(int(q_idx))
                total_question_cost += float(self.q_costs[q_idx])

        elif strategy == "myopic_entropy_all12":
            remaining = list(range(len(self.questions)))
            for _ in range(self.max_stage_b_questions):
                best_q = -1
                best_ig = -1.0
                cur_ent = -float(np.sum(belief * np.log(np.clip(belief, 1e-9, 1.0))))
                for q_idx in remaining:
                    p1 = float(np.sum(belief * self.policy_cpt[:, q_idx]))
                    b1 = self.posterior_update(belief, q_idx, 1)
                    b0 = self.posterior_update(belief, q_idx, 0)
                    e1 = -float(np.sum(b1 * np.log(np.clip(b1, 1e-9, 1.0))))
                    e0 = -float(np.sum(b0 * np.log(np.clip(b0, 1e-9, 1.0))))
                    ig = cur_ent - (p1 * e1 + (1.0 - p1) * e0)
                    if ig > best_ig:
                        best_ig = ig
                        best_q = q_idx
                if best_q < 0 or best_ig <= 0.01:
                    break
                ans = int(observed_answers[best_q])
                belief = self.posterior_update(belief, best_q, ans)
                asked_questions.append(best_q)
                total_question_cost += float(self.q_costs[best_q])
                remaining.remove(best_q)

        elif strategy == "cropguard_two_stage":
            remaining_agro = list(self.agro_q_indices)
            for _ in range(self.max_stage_b_questions):
                best_q: Optional[int] = None
                best_net_voi = 0.0
                for q_idx in remaining_agro:
                    evsi = self.compute_evsi(belief, q_idx)
                    net_voi = evsi - float(self.q_costs[q_idx])
                    if net_voi > best_net_voi:
                        best_net_voi = net_voi
                        best_q = q_idx
                if best_q is None or best_net_voi <= 0.0:
                    break
                ans = int(observed_answers[best_q])
                belief = self.posterior_update(belief, best_q, ans)
                asked_questions.append(best_q)
                total_question_cost += float(self.q_costs[best_q])
                remaining_agro.remove(best_q)
        else:
            raise ValueError(f"Unknown VOI strategy: {strategy}")

        expected_risk, chosen_action = self.compute_bayes_risk(belief)
        return {
            "final_belief": belief,
            "chosen_action": chosen_action,
            "expected_risk": expected_risk,
            "asked_questions": asked_questions,
            "num_questions_asked": len(asked_questions),
            "question_cost_usd": total_question_cost,
        }

    def evaluate_voi_policies(
        self,
        vision_posteriors: Optional[np.ndarray] = None,
        true_labels: Optional[np.ndarray] = None,
        num_episodes: int = 500,
        seed: int = 42,
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluates Vision-Only, Random Inquiry, Myopic Entropy, and CropGuard-X Two-Stage VOI
        either on real checkpoint posteriors `vision_posteriors` (N, 10) + `true_labels` (N,)
        or on synthetic ambiguous confusion pairs. Prevents AttributeError when called on `voi_engine`.
        """
        rng = np.random.default_rng(seed)
        strategies = ["vision_only", "random_inquiry", "myopic_entropy_all12", "cropguard_two_stage"]
        results: Dict[str, Dict[str, float]] = {}
        ambiguous_pairs = [(1, 2), (1, 5), (2, 7), (3, 2), (8, 9), (4, 5)]

        n_eval = len(true_labels) if (vision_posteriors is not None and true_labels is not None) else num_episodes

        for strat in strategies:
            decirc_losses: List[float] = []
            circ_losses: List[float] = []
            q_counts: List[int] = []
            acc_list: List[int] = []

            for ep in range(n_eval):
                if vision_posteriors is not None and true_labels is not None:
                    true_d = int(true_labels[ep])
                    prior = np.clip(vision_posteriors[ep].astype(np.float64), 1e-6, 1.0)
                    prior /= np.sum(prior)
                else:
                    true_d, rival_d = ambiguous_pairs[ep % len(ambiguous_pairs)]
                    prior = np.full(10, 0.015, dtype=np.float64)
                    prior[true_d] = float(rng.uniform(0.34, 0.52))
                    prior[rival_d] = float(rng.uniform(0.32, 0.48))
                    prior /= np.sum(prior)

                obs_decirc = sample_decircularized_holdout_answers(true_d, rng, circular_mode=False)
                ep_out = self.run_episode(prior, obs_decirc, strategy=strat)
                act_d = int(ep_out["chosen_action"])
                decirc_losses.append(float(self.loss_matrix[true_d, act_d]) + float(ep_out["question_cost_usd"]))
                q_counts.append(int(ep_out["num_questions_asked"]))
                acc_list.append(int(act_d == true_d))

                obs_circ = sample_decircularized_holdout_answers(true_d, rng, circular_mode=True)
                ep_circ = self.run_episode(prior, obs_circ, strategy=strat)
                act_c = int(ep_circ["chosen_action"])
                circ_losses.append(float(self.loss_matrix[true_d, act_c]) + float(ep_circ["question_cost_usd"]))

            mean_d = float(np.mean(decirc_losses))
            mean_c = float(np.mean(circ_losses))
            results[strat] = {
                "DeCircularized_Regret_USD": round(mean_d, 2),
                "Circular_Regret_USD": round(mean_c, 2),
                "Circular_Optimism_Bias_USD": round(mean_d - mean_c, 2),
                "Avg_StageB_Questions": round(float(np.mean(q_counts)), 2),
                "Decision_Accuracy_Pct": round(100.0 * float(np.mean(acc_list)), 2),
            }
        return results


def sample_decircularized_holdout_answers(
    true_disease: int,
    rng: np.random.Generator,
    circular_mode: bool = False,
) -> np.ndarray:
    if circular_mode:
        probs = POLICY_CPT_PM[true_disease].copy()
    else:
        z_humid = int(rng.random() < 0.45)
        probs = GENERATOR_BASE_CPT_PG[true_disease].copy()
        if z_humid == 1:
            probs = np.clip(probs + HUMID_CONFOUNDER_SHIFT, 0.02, 0.98)
    return (rng.random(len(probs)) < probs).astype(np.int64)

