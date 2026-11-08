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
                remaining.remove(best_q)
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
        num_episodes: int = 500,
        seed: int = 42,
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluates all 5 inquiry strategies across simulated holdout episodes
        and returns realized agronomic regret and circular optimism statistics.
        """
        rng = np.random.default_rng(seed)
        strategies = [
            "vision_only",
            "random_inquiry",
            "myopic_entropy_all12",
            "circular_simulated",
            "cropguard_two_stage",
        ]
        results: Dict[str, Dict[str, float]] = {}

        for strat in strategies:
            regrets_decirc: List[float] = []
            regrets_circ: List[float] = []
            q_counts: List[int] = []
            correct_decisions: List[float] = []

            for ep in range(num_episodes):
                true_d = int(rng.integers(0, len(self.loss_matrix)))
                prior = np.ones(len(self.loss_matrix)) / len(self.loss_matrix)
                # Noisy visual prior simulating ambiguity
                noise = rng.dirichlet(np.ones(len(self.loss_matrix)) * 1.5)
                prior = 0.55 * prior + 0.45 * noise
                prior /= prior.sum()

                # De-circularized answers
                ans_decirc = sample_decircularized_holdout_answers(true_d, rng, circular_mode=False)
                # Circular answers
                ans_circ = sample_decircularized_holdout_answers(true_d, rng, circular_mode=True)

                strat_run = "cropguard_two_stage" if strat == "circular_simulated" else strat
                res_decirc = self.run_episode(prior, ans_decirc, strategy=strat_run)
                res_circ = self.run_episode(prior, ans_circ, strategy=strat_run)

                loss_decirc = self.loss_matrix[true_d, res_decirc["chosen_action"]] + res_decirc["question_cost_usd"]
                loss_circ = self.loss_matrix[true_d, res_circ["chosen_action"]] + res_circ["question_cost_usd"]

                regrets_decirc.append(loss_decirc)
                regrets_circ.append(loss_circ)
                q_counts.append(res_decirc["num_questions_asked"])
                correct_decisions.append(float(res_decirc["chosen_action"] == true_d))

            mean_decirc = float(np.mean(regrets_decirc))
            mean_circ = float(np.mean(regrets_circ))
            results[strat] = {
                "decircularized_regret_mean": round(mean_decirc, 2),
                "circular_regret_mean": round(mean_circ, 2),
                "optimism_bias": round(mean_decirc - mean_circ, 2),
                "mean_questions": round(float(np.mean(q_counts)), 2),
                "decision_accuracy_pct": round(float(np.mean(correct_decisions)) * 100.0, 1),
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
